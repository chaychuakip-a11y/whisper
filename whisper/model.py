from dataclasses import dataclass
from typing import Dict
from typing import Iterable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch import nn

from .transcribe import transcribe as transcribe_function
from .decoding import detect_language as detect_language_function, decode as decode_function


@dataclass
class ModelDimensions:
    n_mels: int
    n_audio_ctx: int
    n_audio_state: int
    n_audio_head: int
    n_audio_layer: int
    n_vocab: int
    n_text_ctx: int
    n_text_state: int
    n_text_head: int
    n_text_layer: int


class LayerNorm(nn.LayerNorm):
    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.float()).type(x.dtype)


class Linear(nn.Linear):
    def forward(self, x: Tensor) -> Tensor:
        return F.linear(
            x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype)
        )


class Conv1d(nn.Conv1d):
    def _conv_forward(self, x: Tensor, weight: Tensor, bias: Optional[Tensor]) -> Tensor:
        return super()._conv_forward(
            x, weight.to(x.dtype), None if bias is None else bias.to(x.dtype)
        )


def sinusoids(length, channels, max_timescale=10000):
    """Returns sinusoids for positional embedding"""
    assert channels % 2 == 0
    log_timescale_increment = np.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2))
    scaled_time = torch.arange(length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
    return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)


class MultiHeadAttention(nn.Module):
    def __init__(self, n_state: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.query = Linear(n_state, n_state)
        self.key = Linear(n_state, n_state, bias=False)
        self.value = Linear(n_state, n_state)
        self.out = Linear(n_state, n_state)

    def forward(
        self,
        x: Tensor,
        xa: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        kv_cache: Optional[dict] = None,
    ):
        q = self.query(x)

        if kv_cache is None or xa is None or self.key not in kv_cache:
            # hooks, if installed (i.e. kv_cache is not None), will prepend the cached kv tensors;
            # otherwise, perform key/value projections for self- or cross-attention as usual.
            k = self.key(x if xa is None else xa)
            v = self.value(x if xa is None else xa)
        else:
            # for cross-attention, calculate keys and values once and reuse in subsequent calls.
            k = kv_cache[self.key]
            v = kv_cache[self.value]

        wv, qk = self.qkv_attention(q, k, v, mask)
        return self.out(wv), qk

    def qkv_attention(self, q: Tensor, k: Tensor, v: Tensor, mask: Optional[Tensor] = None):
        n_batch, n_ctx, n_state = q.shape
        scale = (n_state // self.n_head) ** -0.25
        q = q.view(*q.shape[:2], self.n_head, -1).permute(0, 2, 1, 3) * scale
        k = k.view(*k.shape[:2], self.n_head, -1).permute(0, 2, 3, 1) * scale
        v = v.view(*v.shape[:2], self.n_head, -1).permute(0, 2, 1, 3)

        qk = q @ k
        if mask is not None:
            qk = qk + mask[:n_ctx, :n_ctx]
        qk = qk.float()

        w = F.softmax(qk, dim=-1).to(q.dtype)
        return (w @ v).permute(0, 2, 1, 3).flatten(start_dim=2), qk.detach()


class ResidualAttentionBlock(nn.Module):
    def __init__(self, n_state: int, n_head: int, cross_attention: bool = False):
        super().__init__()

        self.attn = MultiHeadAttention(n_state, n_head)
        self.attn_ln = LayerNorm(n_state)

        self.cross_attn = MultiHeadAttention(n_state, n_head) if cross_attention else None
        self.cross_attn_ln = LayerNorm(n_state) if cross_attention else None

        n_mlp = n_state * 4
        self.mlp = nn.Sequential(Linear(n_state, n_mlp), nn.GELU(), Linear(n_mlp, n_state))
        self.mlp_ln = LayerNorm(n_state)

    def forward(
        self,
        x: Tensor,
        xa: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        kv_cache: Optional[dict] = None,
        cross_attention = True,
    ):
        x = x + self.attn(self.attn_ln(x), mask=mask, kv_cache=kv_cache)[0]
        if self.cross_attn and cross_attention:
            x = x + self.cross_attn(self.cross_attn_ln(x), xa, kv_cache=kv_cache)[0]
        x = x + self.mlp(self.mlp_ln(x))
        return x


class AudioEncoder(nn.Module):
    def __init__(self, n_mels: int, n_ctx: int, n_state: int, n_head: int, n_layer: int):
        super().__init__()
        self.conv1 = Conv1d(n_mels, n_state, kernel_size=3, padding=1)
        self.conv2 = Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1)
        self.register_buffer("positional_embedding", sinusoids(n_ctx, n_state))

        self.blocks: Iterable[ResidualAttentionBlock] = nn.ModuleList(
            [ResidualAttentionBlock(n_state, n_head) for _ in range(n_layer)]
        )
        self.ln_post = LayerNorm(n_state)

    def forward(self, x: Tensor):
        """
        x : torch.Tensor, shape = (batch_size, n_mels, n_ctx)
            the mel spectrogram of the audio
        """
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1)

        positional_embedding = self.positional_embedding[:x.shape[1]]
        
        assert x.shape[1:] == positional_embedding.shape, "incorrect audio shape"
        x = (x + positional_embedding).to(x.dtype)

        for block in self.blocks:
            x = block(x)

        x = self.ln_post(x)
        return x


class TextDecoder(nn.Module):
    def __init__(self, n_vocab: int, n_ctx: int, n_state: int, n_head: int, n_layer: int):
        super().__init__()

        self.token_embedding = nn.Embedding(n_vocab, n_state)
        self.positional_embedding = nn.Parameter(torch.empty(n_ctx, n_state))

        self.blocks: Iterable[ResidualAttentionBlock] = nn.ModuleList(
            [ResidualAttentionBlock(n_state, n_head, cross_attention=True) for _ in range(n_layer)]
        )
        self.ln = LayerNorm(n_state)

        mask = torch.empty(n_ctx, n_ctx).fill_(-np.inf).triu_(1)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x: Tensor, xa: Tensor, kv_cache: Optional[dict] = None):
        """
        x : torch.LongTensor, shape = (batch_size, <= n_ctx)
            the text tokens
        xa : torch.Tensor, shape = (batch_size, n_mels, n_audio_ctx)
            the encoded audio features to be attended on
        """
        # import pdb
        # pdb.set_trace()
        offset = next(iter(kv_cache.values())).shape[1] if kv_cache else 0
        x = self.token_embedding(x) + self.positional_embedding[offset : offset + x.shape[-1]]
        x = x.to(xa.dtype)

        for block in self.blocks:
            x = block(x, xa, mask=self.mask, kv_cache=kv_cache)

        x = self.ln(x)
        logits = (x @ torch.transpose(self.token_embedding.weight.to(x.dtype), 0, 1)).float()

        return logits

class LMTextDecoder(nn.Module):
    def __init__(self, n_vocab: int, n_ctx: int, n_state: int, n_head: int, n_layer: int):
        super().__init__()

        self.token_embedding = nn.Embedding(n_vocab, n_state)
        self.positional_embedding = nn.Parameter(torch.empty(n_ctx, n_state))

        self.blocks: Iterable[ResidualAttentionBlock] = nn.ModuleList(
            [ResidualAttentionBlock(n_state, n_head, cross_attention=True) for _ in range(n_layer)]
        )
        self.ln = LayerNorm(n_state)

        mask = torch.empty(n_ctx, n_ctx).fill_(-np.inf).triu_(1)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x: Tensor, kv_cache: Optional[dict] = None):
        """
        x : torch.LongTensor, shape = (batch_size, <= n_ctx)
            the text tokens
        xa : torch.Tensor, shape = (batch_size, n_mels, n_audio_ctx)
            the encoded audio features to be attended on
        """
        # import pdb
        # pdb.set_trace()
        offset = next(iter(kv_cache.values())).shape[1] if kv_cache else 0
        x = self.token_embedding(x) + self.positional_embedding[offset : offset + x.shape[-1]]
        #x = x.to(xa.dtype)

        for block in self.blocks:
            x = block(x, mask=self.mask, kv_cache=kv_cache, cross_attention=False)

        x = self.ln(x)
        logits = (x @ torch.transpose(self.token_embedding.weight.to(x.dtype), 0, 1)).float()

        return logits

class CTC_Loss(nn.Module):
    def __init__(self, 
        dtype: Optional[torch.dtype]=torch.float16,
        device: Optional[torch.device]=torch.device('cpu')):
        super(CTC_Loss, self).__init__()

        self.dtype = dtype
        self.device = device

        self.ctc_dnn1 = nn.Conv1d(
            in_channels=1280,
            out_channels=2048,
            kernel_size=1,
            padding=0,
            #dtype=self.dtype,
            #device=self.device,
        )
        # self.ctc_dnn1 = nn.Identity()
        self.ctc_dnn2 = nn.Conv1d(
            in_channels=2048,
            out_channels=1280,
            kernel_size=1,
            stride=1,
            padding=0,
            #dtype=self.dtype,
            #device=self.device,
        )
        # self.ctc_dnn2 = nn.Identity()
        # self.ctc_dnn3 = nn.Conv1d(
        #     in_channels=512,
        #     out_channels=128,
        #     kernel_size=1,
        #     stride=1,
        #     padding=0,
        #     #dtype=self.dtype,
        #     #device=self.device,
        # )
        self.ctc_out = nn.Conv1d(
            in_channels=1280,
            out_channels=46,
            kernel_size=1,
            stride=1,
            padding=0,
            #dtype=self.dtype,
            #device=self.device,
        )
        #self.ctc_fa   = CTCForcedAligner(blank=51865)
        self.ctc_loss = torch.nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)

    def forward_one(self, x):
        x = F.gelu(self.ctc_dnn1(x.permute(1,2,0))) # CTC_loss IN->(t b c)   b c t
        x = F.gelu(self.ctc_dnn2(x)) # CTC_loss IN->(t b c)   b c t
        # x = F.gelu(self.ctc_dnn3(x))
        x = self.ctc_out(x).permute(2,0,1) # CTC_loss IN->(t b c)
        x = F.log_softmax(x,dim=-1)
        return x


    
    def forward(self,x,meta):

        tg_pos = None

        bsz, t = meta['ED_LABEL'].shape
        ctc_label = meta['ED_LABEL'].clone()
        # ctc_label = ctc_label[ctc_label != 50257].reshape(bsz, t-1) ## 去掉结束符
        #ctc_label = ctc_label[:, 4:] ## ctc_label:(b,t) ## 去掉起始符
        # print(ctc_label[0])

        ctc_lstm_mask = meta["DATA_MASK"].permute(1,0)
        # x = self.ctc_lstm(x, ctc_lstm_mask)
        # print(x.shape, ctc_label.shape) # torch.Size([542, 3, 1024]) torch.Size([52, 3])
        x = F.gelu(self.ctc_dnn1(x.permute(1,2,0))) # CTC_loss IN->(t b c)   b c t
        x = F.gelu(self.ctc_dnn2(x)) # CTC_loss IN->(t b c)   b c t
        # x = F.gelu(self.ctc_dnn3(x))
        x = self.ctc_out(x).permute(2,0,1) # CTC_loss IN->(t b c)

        ctc_lstm_mask = clip_mask(ctc_lstm_mask, x.size(0), 0)
        # print("ctc_lstm_mask",ctc_lstm_mask.size()) #(T,B,1)
        inputs_length = ctc_lstm_mask.permute(1,0).sum(-1)
        # print("input_lengths",inputs_length.size()) #input_lengths torch.Size([3])

        """ # cal CTC align pos """
        tg_pos = None
        tg_durs = None
        # tg_pos, tg_durs = self.align(x,ctc_label,inputs_length,meta)
        # # # print('done: ', x.shape, tg_pos.shape)  #torch.Size([262, 7, 51866]) torch.Size([7, 36])
        # print(tg_pos[0], tg_durs[0])

        x = F.log_softmax(x,dim=-1)
        
        target_lengths = (ctc_label>=0).sum(1)
        # print("target_lenth",target_lengths.shape, x.shape, ctc_label.shape)    #target_lenth torch.Size([52]) torch.Size([542, 3, 6667]) torch.Size([52, 3])
        
        # (T,N,C)  (N,S)  (N)  (N)
        ctc_loss = self.ctc_loss(x.float(),ctc_label,inputs_length.long(),target_lengths.long())

        #print("ctc_loss",ctc_loss)

        return ctc_loss,x

    def align(self,x,ctc_label,inputs_length,meta):
        """ 
            input:  [x, input_lens, label] 
            inputs_length: (B,T)
            ctc_label:     (B,U)
            x:             (B,T,D)
            add_eos:       print out eos or not

        """
        """     EXAMPLE
            B,T,H=2,4,3
            x=torch.randn(B,T,H)
            xl=torch.from_numpy(np.array([3,4]))
            y=[[1,2],[2,2,1]]
            tg_pos=self.ctc_fa(x, xl, y,add_eos=False) 
        """

        align_label=[]
        for i in range(ctc_label.size(0)):
            tmp_lab = ctc_label[i]
            tmp_lab = tmp_lab[tmp_lab>=0]
            align_label.append(tmp_lab)
        # print(align_label)
        # print(x.shape, inputs_length.int())  #torch.Size([470, 4, 6667])    [4]

        tg_pos, tg_durs = self.ctc_fa(x.permute(1,0,2),inputs_length.int(),align_label,add_eos=False) 
        tg_pos = tg_pos[:,:-1]
        # print('tg_pos:',tg_pos.size())  #tg_pos: torch.Size([7, 36])
        att_mask = meta["ED_LABEL_MASK"][:, 4:]
        # print('att_mask:',att_mask.size())

        tg_pos[att_mask==0]=-1
        
        return tg_pos, tg_durs

class Whisper(nn.Module):
    def __init__(self, dims: ModelDimensions):
        super().__init__()
        self.dims = dims
        self.encoder = AudioEncoder(
            self.dims.n_mels,
            self.dims.n_audio_ctx,
            # self.dims.n_audio_state,
            1280,
            self.dims.n_audio_head,
            self.dims.n_audio_layer,
        )
        self.decoder = TextDecoder(
            self.dims.n_vocab,
            self.dims.n_text_ctx,
            # self.dims.n_text_state,
            1280,
            self.dims.n_text_head,
            self.dims.n_text_layer,
        )
        #self.ctc_loss = CTC_Loss(self.dtype, self.device)
        self.ctc_loss = CTC_Loss()

    def embed_audio(self, mel: torch.Tensor):
        return self.encoder(mel)
    def add_lm(self, lm_model):
        self.lm_decoder = lm_model

    def logits(self, tokens: torch.Tensor, audio_features: torch.Tensor):
        return self.decoder(tokens, audio_features)

    def forward(self, mel: torch.Tensor, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.decoder(tokens, self.encoder(mel))

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def is_multilingual(self):
        return self.dims.n_vocab == 51865

    def install_kv_cache_hooks(self, cache: Optional[dict] = None):
        """
        The `MultiHeadAttention` module optionally accepts `kv_cache` which stores the key and value
        tensors calculated for the previous positions. This method returns a dictionary that stores
        all caches, and the necessary hooks for the key and value projection modules that save the
        intermediate tensors to be reused during later calculations.

        Returns
        -------
        cache : Dict[nn.Module, torch.Tensor]
            A dictionary object mapping the key/value projection modules to its cache
        hooks : List[RemovableHandle]
            List of PyTorch RemovableHandle objects to stop the hooks to be called
        """
        cache = {**cache} if cache is not None else {}
        hooks = []

        def save_to_cache(module, _, output):
            if module not in cache or output.shape[1] > self.decoder.positional_embedding.shape[0]:
                cache[module] = output  # save as-is, for the first token or cross attention
            else:
                cache[module] = torch.cat([cache[module], output], dim=1).detach()
            return cache[module]

        def install_hooks(layer: nn.Module):
            if isinstance(layer, MultiHeadAttention):
                hooks.append(layer.key.register_forward_hook(save_to_cache))
                hooks.append(layer.value.register_forward_hook(save_to_cache))

        self.decoder.apply(install_hooks)
        return cache, hooks

    detect_language = detect_language_function
    transcribe = transcribe_function
    decode = decode_function

class WhisperLM(nn.Module):
    def __init__(self, dims: ModelDimensions):
        super().__init__()
        self.dims = dims
        self.encoder = AudioEncoder(
            self.dims.n_mels,
            self.dims.n_audio_ctx,
            self.dims.n_audio_state,
            self.dims.n_audio_head,
            self.dims.n_audio_layer,
        )
        
        self.decoder = LMTextDecoder(
            self.dims.n_vocab,
            self.dims.n_text_ctx,
            self.dims.n_text_state,
            self.dims.n_text_head,
            self.dims.n_text_layer,
        )
    def embed_audio(self, mel: torch.Tensor):
        return self.encoder(mel)

    def logits(self, tokens: torch.Tensor, audio_features: torch.Tensor):
        return self.decoder(tokens, audio_features)

    def forward(self, mel: torch.Tensor, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.decoder(tokens, self.encoder(mel))

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def is_multilingual(self):
        return self.dims.n_vocab == 51865

    def install_kv_cache_hooks(self, cache: Optional[dict] = None):
        """
        The `MultiHeadAttention` module optionally accepts `kv_cache` which stores the key and value
        tensors calculated for the previous positions. This method returns a dictionary that stores
        all caches, and the necessary hooks for the key and value projection modules that save the
        intermediate tensors to be reused during later calculations.

        Returns
        -------
        cache : Dict[nn.Module, torch.Tensor]
            A dictionary object mapping the key/value projection modules to its cache
        hooks : List[RemovableHandle]
            List of PyTorch RemovableHandle objects to stop the hooks to be called
        """
        cache = {**cache} if cache is not None else {}
        hooks = []

        def save_to_cache(module, _, output):
            if module not in cache or output.shape[1] > self.decoder.positional_embedding.shape[0]:
                cache[module] = output  # save as-is, for the first token or cross attention
            else:
                cache[module] = torch.cat([cache[module], output], dim=1).detach()
            return cache[module]

        def install_hooks(layer: nn.Module):
            if isinstance(layer, MultiHeadAttention):
                hooks.append(layer.key.register_forward_hook(save_to_cache))
                hooks.append(layer.value.register_forward_hook(save_to_cache))

        self.decoder.apply(install_hooks)
        return cache, hooks

    detect_language = detect_language_function
    transcribe = transcribe_function
    decode = decode_function


class CTC_Loss_cdx(nn.Module):
    def __init__(self, 
        dtype: Optional[torch.dtype]=torch.float16,
        device: Optional[torch.device]=torch.device('cpu')):
        super(CTC_Loss_cdx, self).__init__()

        self.dtype = dtype
        self.device = device

        self.ctc_dnn1 = nn.Conv1d(
            in_channels=1280,
            out_channels=512,
            kernel_size=3,
            padding=1,
            #dtype=self.dtype,
            #device=self.device,
        )
        # self.ctc_dnn1 = nn.Identity()
        self.ctc_dnn2 = nn.Conv1d(
            in_channels=512,
            out_channels=128,
            kernel_size=3,
            stride=1,
            padding=1,
            #dtype=self.dtype,
            #device=self.device,
        )
        # self.ctc_dnn2 = nn.Identity()
        # self.ctc_dnn3 = nn.Conv1d(
        #     in_channels=512,
        #     out_channels=128,
        #     kernel_size=1,
        #     stride=1,
        #     padding=0,
        #     #dtype=self.dtype,
        #     #device=self.device,
        # )
        self.ctc_out = nn.Conv1d(
            in_channels=128,
            out_channels=46,
            kernel_size=3,
            stride=1,
            padding=1,
            #dtype=self.dtype,
            #device=self.device,
        )
        #self.ctc_fa   = CTCForcedAligner(blank=51865)
        self.ctc_loss = torch.nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)

    def forward_one(self, x):
        x = F.gelu(self.ctc_dnn1(x.permute(1,2,0))) # CTC_loss IN->(t b c)   b c t
        x = F.gelu(self.ctc_dnn2(x)) # CTC_loss IN->(t b c)   b c t
        # x = F.gelu(self.ctc_dnn3(x))
        x = self.ctc_out(x).permute(2,0,1) # CTC_loss IN->(t b c)
        x = F.log_softmax(x,dim=-1)
        return x


    
    def forward(self,x,meta):

        tg_pos = None

        bsz, t = meta['ED_LABEL'].shape
        ctc_label = meta['ED_LABEL'].clone()
        # ctc_label = ctc_label[ctc_label != 50257].reshape(bsz, t-1) ## 去掉结束符
        #ctc_label = ctc_label[:, 4:] ## ctc_label:(b,t) ## 去掉起始符
        # print(ctc_label[0])

        ctc_lstm_mask = meta["DATA_MASK"].permute(1,0)
        # x = self.ctc_lstm(x, ctc_lstm_mask)
        # print(x.shape, ctc_label.shape) # torch.Size([542, 3, 1024]) torch.Size([52, 3])
        x = F.gelu(self.ctc_dnn1(x.permute(1,2,0))) # CTC_loss IN->(t b c)   b c t
        x = F.gelu(self.ctc_dnn2(x)) # CTC_loss IN->(t b c)   b c t
        # x = F.gelu(self.ctc_dnn3(x))
        x = self.ctc_out(x).permute(2,0,1) # CTC_loss IN->(t b c)

        ctc_lstm_mask = clip_mask(ctc_lstm_mask, x.size(0), 0)
        # print("ctc_lstm_mask",ctc_lstm_mask.size()) #(T,B,1)
        inputs_length = ctc_lstm_mask.permute(1,0).sum(-1)
        # print("input_lengths",inputs_length.size()) #input_lengths torch.Size([3])

        """ # cal CTC align pos """
        tg_pos = None
        tg_durs = None
        # tg_pos, tg_durs = self.align(x,ctc_label,inputs_length,meta)
        # # # print('done: ', x.shape, tg_pos.shape)  #torch.Size([262, 7, 51866]) torch.Size([7, 36])
        # print(tg_pos[0], tg_durs[0])

        x = F.log_softmax(x,dim=-1)
        
        target_lengths = (ctc_label>=0).sum(1)
        # print("target_lenth",target_lengths.shape, x.shape, ctc_label.shape)    #target_lenth torch.Size([52]) torch.Size([542, 3, 6667]) torch.Size([52, 3])
        
        # (T,N,C)  (N,S)  (N)  (N)
        ctc_loss = self.ctc_loss(x.float(),ctc_label,inputs_length.long(),target_lengths.long())

        #print("ctc_loss",ctc_loss)

        return ctc_loss,x

    def align(self,x,ctc_label,inputs_length,meta):
        """ 
            input:  [x, input_lens, label] 
            inputs_length: (B,T)
            ctc_label:     (B,U)
            x:             (B,T,D)
            add_eos:       print out eos or not

        """
        """     EXAMPLE
            B,T,H=2,4,3
            x=torch.randn(B,T,H)
            xl=torch.from_numpy(np.array([3,4]))
            y=[[1,2],[2,2,1]]
            tg_pos=self.ctc_fa(x, xl, y,add_eos=False) 
        """

        align_label=[]
        for i in range(ctc_label.size(0)):
            tmp_lab = ctc_label[i]
            tmp_lab = tmp_lab[tmp_lab>=0]
            align_label.append(tmp_lab)
        # print(align_label)
        # print(x.shape, inputs_length.int())  #torch.Size([470, 4, 6667])    [4]

        tg_pos, tg_durs = self.ctc_fa(x.permute(1,0,2),inputs_length.int(),align_label,add_eos=False) 
        tg_pos = tg_pos[:,:-1]
        # print('tg_pos:',tg_pos.size())  #tg_pos: torch.Size([7, 36])
        att_mask = meta["ED_LABEL_MASK"][:, 4:]
        # print('att_mask:',att_mask.size())

        tg_pos[att_mask==0]=-1
        
        return tg_pos, tg_durs


class Whisper_cdx(nn.Module):
    def __init__(self, dims: ModelDimensions):
        super().__init__()
        self.dims = dims
        self.encoder = AudioEncoder(
            self.dims.n_mels,
            self.dims.n_audio_ctx,
            # self.dims.n_audio_state,
            1280,
            self.dims.n_audio_head,
            self.dims.n_audio_layer,
        )
        self.decoder = TextDecoder(
            self.dims.n_vocab,
            self.dims.n_text_ctx,
            # self.dims.n_text_state,
            1280,
            self.dims.n_text_head,
            self.dims.n_text_layer,
        )
        #self.ctc_loss = CTC_Loss(self.dtype, self.device)
        self.ctc_loss = CTC_Loss_cdx()

    def embed_audio(self, mel: torch.Tensor):
        return self.encoder(mel)
    def add_lm(self, lm_model):
        self.lm_decoder = lm_model

    def logits(self, tokens: torch.Tensor, audio_features: torch.Tensor):
        return self.decoder(tokens, audio_features)

    def forward(self, mel: torch.Tensor, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.decoder(tokens, self.encoder(mel))

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def is_multilingual(self):
        return self.dims.n_vocab == 51865

    def install_kv_cache_hooks(self, cache: Optional[dict] = None):
        """
        The `MultiHeadAttention` module optionally accepts `kv_cache` which stores the key and value
        tensors calculated for the previous positions. This method returns a dictionary that stores
        all caches, and the necessary hooks for the key and value projection modules that save the
        intermediate tensors to be reused during later calculations.

        Returns
        -------
        cache : Dict[nn.Module, torch.Tensor]
            A dictionary object mapping the key/value projection modules to its cache
        hooks : List[RemovableHandle]
            List of PyTorch RemovableHandle objects to stop the hooks to be called
        """
        cache = {**cache} if cache is not None else {}
        hooks = []

        def save_to_cache(module, _, output):
            if module not in cache or output.shape[1] > self.decoder.positional_embedding.shape[0]:
                cache[module] = output  # save as-is, for the first token or cross attention
            else:
                cache[module] = torch.cat([cache[module], output], dim=1).detach()
            return cache[module]

        def install_hooks(layer: nn.Module):
            if isinstance(layer, MultiHeadAttention):
                hooks.append(layer.key.register_forward_hook(save_to_cache))
                hooks.append(layer.value.register_forward_hook(save_to_cache))

        self.decoder.apply(install_hooks)
        return cache, hooks

    detect_language = detect_language_function
    transcribe = transcribe_function
    decode = decode_function



