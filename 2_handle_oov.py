import argparse
import os
import re
import sys
import subprocess

def clean_word(word):
    """简单清洗单词：转小写，去除部分标点 (保留数字)"""
    word = word.lower()
    word = re.sub(r'[^\w\s]', '', word)
    return word

def extract_vocab_from_mlf(mlf_path):
    print(f"[{mlf_path}] Extracting vocabulary...")
    vocab = set()
    with open(mlf_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            parts = line.strip().split('\t', 1)
            if len(parts) == 2:
                for w in parts[1].split():
                    cw = clean_word(w)
                    if cw: vocab.add(cw)
    return vocab

def load_base_dict(dict_path):
    print(f"[{dict_path}] Loading base dictionary...")
    base_dict = {}
    with open(dict_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            parts = line.split('\t', 1)
            if len(parts) == 2:
                base_dict[parts[0].lower()] = parts[1].strip()
    return base_dict

def parse_tts_output(frontinfo_path):
    """
    解析 G2P 引擎输出的两行关联格式
    """
    print(f"[{frontinfo_path}] Parsing TTS G2P output...")
    oov_dict = {}
    
    if not os.path.exists(frontinfo_path):
        print(f"Error: 找不到 G2P 输出文件 {frontinfo_path}")
        sys.exit(1)
        
    current_word = None
    
    with open(frontinfo_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            
            # 1. 抓取原始输入词
            m_no = re.match(r'No\.\d+\s*:\s*(.*)', line)
            if m_no:
                current_word = m_no.group(1).strip().lower()
                continue
                
            # 2. 抓取对应的发音组合
            if line.startswith('frontinfo:') and current_word:
                raw_data = line.split('frontinfo:', 1)[1].strip()
                
                phoneme_groups = re.findall(r'\(\((.*?)\)', raw_data)
                if phoneme_groups:
                    clean_phonemes = " ".join(phoneme_groups)
                    clean_phonemes = re.sub(r'\s+', ' ', clean_phonemes).strip()
                    oov_dict[current_word] = clean_phonemes
                    
                current_word = None 
                
    return oov_dict

def main():
    parser = argparse.ArgumentParser(description="Fully Automated OOV Lexicon Generation Pipeline.")
    parser.add_argument("--mlf", required=True, help="Path to clean MLF text")
    parser.add_argument("--base_dict", required=True, help="Path to clean base dictionary")
    parser.add_argument("--tts_dir", required=True, help="Directory containing the TTS engine")
    parser.add_argument("--final_lexicon", required=True, help="Path to save the final merged lexicon")
    
    args = parser.parse_args()
    
    # 输出目录 (复用 final_lexicon 所在的目录)
    out_dir = os.path.dirname(args.final_lexicon)
    os.makedirs(out_dir, exist_ok=True)

    # 1. 提取词表并对比
    vocab = extract_vocab_from_mlf(args.mlf)
    base_dict = load_base_dict(args.base_dict)
    
    oov_words = sorted(list(vocab - set(base_dict.keys())))
    print(f"\n--- Statistics ---")
    print(f"Unique words in text: {len(vocab)}")
    print(f"Words in base dict  : {len(base_dict)}")
    print(f"OOV words to predict: {len(oov_words)}")
    print(f"------------------\n")

    if len(oov_words) == 0:
        print("No OOV words found! Copying base dict to final lexicon.")
        with open(args.final_lexicon, 'w', encoding='utf-8') as f:
            for w, p in base_dict.items():
                f.write(f"{w}\t{p}\n")
        sys.exit(0)

    # 2. 将 OOV 词写入 input.txt
    tts_input_path = os.path.join(args.tts_dir, "input.txt")
    print(f"Writing OOV words to G2P input: {tts_input_path}")
    with open(tts_input_path, 'w', encoding='utf-8') as f:
        for w in oov_words:
            f.write(f"{w}\n")

    # 3. 核心调用：执行 run0.sh，并将控制台输出单独写入 log 文件
    log_file_path = os.path.join(out_dir, "g2p_engine.log")
    print(f"Executing G2P engine: bash run0.sh in {args.tts_dir}")
    print(f"-> Engine execution logs will be saved to: {log_file_path}")
    
    try:
        # 重定向标准输出和错误到专门的 log 文件，绝不污染 frontinfo.txt
        with open(log_file_path, 'w', encoding='utf-8') as out_log:
            subprocess.run(
                ["bash", "run0.sh"], 
                cwd=args.tts_dir, 
                stdout=out_log, 
                stderr=subprocess.STDOUT, 
                check=True
            )
    except subprocess.CalledProcessError as e:
        print(f"Error: G2P engine execution failed with exit code {e.returncode}")
        print(f"Please check the log file for details: {log_file_path}")
        sys.exit(1)

    # 4. 去解析引擎独立生成的 frontinfo.txt
    tts_output_path = os.path.join(args.tts_dir, "frontinfo.txt")
    oov_dict = parse_tts_output(tts_output_path)
    print(f"Successfully parsed {len(oov_dict)} pronunciations from G2P output.")

    # 5. 合并并保存
    final_dict = base_dict.copy()
    final_dict.update(oov_dict)
    
    print(f"Saving final merged lexicon to: {args.final_lexicon}")
    with open(args.final_lexicon, 'w', encoding='utf-8') as f:
        for word in sorted(final_dict.keys()):
            f.write(f"{word}\t{final_dict[word]}\n")
            
    print("\nSUCCESS! Lexicon generation pipeline completed.")

if __name__ == "__main__":
    main()