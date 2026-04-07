import os
import argparse
import sys
from whisper.tokenizer import get_tokenizer

def get_target_lang_token_id(lan_code):
    """获取指定语种在 Whisper 中的特定 Token ID"""
    tokenizer = get_tokenizer(multilingual=True)
    # Whisper 的语种 token 格式如 "<|hu|>"
    lang_token_str = f"<|{lan_code}|>"
    # encode 会返回包含单个 id 的列表
    tokens = tokenizer.encode(lang_token_str, allowed_special="all")
    if not tokens:
        print(f"Error: 无法获取语种 {lan_code} 的 Token ID。请检查语种缩写是否正确。")
        sys.exit(1)
    return tokens[0]

def decode_tokens_to_text(bbpe_tokens, language_code):
    """将数字 token 列表解码为纯文本"""
    bbpe_int = [int(x) for x in bbpe_tokens]
    tokenizer = get_tokenizer(multilingual=True, language=language_code, task='transcribe')
    return tokenizer.decode(bbpe_int)

def process_file(filepath, out_f, language_code, target_lan_id):
    print(f"Processing: {filepath}")
    dropped_count = 0
    kept_count = 0
    
    with open(filepath, 'r', encoding='utf-8') as in_f:
        bbpe = []
        wavid = ""
        
        for line in in_f:
            line = line.strip()
            if not line:
                continue
                
            if '.lab' in line:
                wavid = line.split('/')[-1].replace('.lab', '')
                bbpe = []
            elif line == '.':
                if len(bbpe) > 5:
                    # 核心改动：基于 Whisper 语种 Token 进行硬核过滤
                    current_lan_id = int(bbpe[1])
                    if current_lan_id != target_lan_id:
                        # 发现语种不匹配，直接丢弃
                        dropped_count += 1
                        continue
                        
                    try:
                        # 裁剪掉前4个和最后1个控制 token 进行解码
                        txt = decode_tokens_to_text(bbpe[4:-1], language_code)
                        out_f.write(f"{wavid}\t{txt}\n")
                        kept_count += 1
                    except Exception as e:
                        print(f"Error decoding {wavid}: {e}")
                else:
                    print(f"Warning: {wavid} token sequence too short to decode.")
            else:
                bbpe.append(line)
                
    print(f"  -> Kept: {kept_count} lines, Dropped (Language Mismatch): {dropped_count} lines.")

def main():
    parser = argparse.ArgumentParser(description="Convert BBPE tokens to MLF, filtering by native Language Token.")
    parser.add_argument("--input_path", required=True, help="Path to input .txt file or directory")
    parser.add_argument("--lan", required=True, help="Target language code (e.g., 'hu')")
    parser.add_argument("--output_file", required=True, help="Path for the output text MLF file")

    args = parser.parse_args()

    # 获取目标语种的强校验 Token ID
    target_lan_id = get_target_lang_token_id(args.lan)

    print(f"--- Configuration ---")
    print(f"Input Path : {args.input_path}")
    print(f"Language   : {args.lan} (Token ID: {target_lan_id})")
    print(f"Output MLF : {args.output_file}")
    print(f"---------------------\n")

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    with open(args.output_file, 'w', encoding='utf-8') as out_f:
        if os.path.isfile(args.input_path):
            process_file(args.input_path, out_f, args.lan, target_lan_id)
        elif os.path.isdir(args.input_path):
            for file in os.listdir(args.input_path):
                if file.endswith('.txt'):
                    process_file(os.path.join(args.input_path, file), out_f, args.lan, target_lan_id)
        else:
            print(f"Error: Invalid input path {args.input_path}")
            sys.exit(1)
            
    print(f"\nDecoding and Token-level filtering completed. Saved to {args.output_file}")

if __name__ == "__main__":
    main()