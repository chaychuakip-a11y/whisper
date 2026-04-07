# Text to phone sequence
import argparse
import os
import re
import sys

def clean_word(word):
    """基础清洗：转小写，去标点"""
    word = word.lower()
    word = re.sub(r'[^\w\s]', '', word)
    return word

def load_existing_phoneset(phoneset_path):
    """加载已有的音素表：格式为 Phone\tID"""
    print(f"Loading existing phoneset from: {phoneset_path}")
    phone2id = {}
    with open(phoneset_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            parts = line.split()
            if len(parts) == 2:
                phone2id[parts[0]] = parts[1]
    return phone2id

def load_lexicon(lexicon_path):
    """加载词典：格式为 Word\tPhonemes"""
    print(f"Loading lexicon from: {lexicon_path}")
    lexicon = {}
    with open(lexicon_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            parts = line.split('\t', 1)
            if len(parts) == 2:
                lexicon[parts[0]] = parts[1].split()
    return lexicon

def process_mlf_to_phone_ids(mlf_path, lexicon, phone2id, output_label_path):
    print(f"Converting MLF to Phone IDs...")
    success_count = 0
    fail_count = 0
    missing_phones = set()
    
    with open(mlf_path, 'r', encoding='utf-8') as fin, \
         open(output_label_path, 'w', encoding='utf-8') as fout:
             
        for line in fin:
            if not line.strip(): continue
            parts = line.strip().split('\t', 1)
            if len(parts) != 2: continue
            
            wavid, text = parts[0], parts[1]
            phone_id_sequence = []
            is_valid = True
            
            for word in text.split():
                cw = clean_word(word)
                if not cw: continue
                
                if cw in lexicon:
                    for p in lexicon[cw]:
                        if p in phone2id:
                            phone_id_sequence.append(phone2id[p])
                        else:
                            missing_phones.add(p)
                            is_valid = False
                else:
                    is_valid = False
                    break
                    
            if is_valid and phone_id_sequence:
                fout.write(f"*/{wavid}.lab\n")
                fout.write('\n'.join(phone_id_sequence) + '\n.\n')
                success_count += 1
            else:
                fail_count += 1
                
    if missing_phones:
        print(f"CRITICAL ERROR: 以下音素在你的音素表中不存在: {missing_phones}")
        sys.exit(1)

    print(f"Conversion complete! Kept: {success_count}, Failed: {fail_count}")

def main():
    parser = argparse.ArgumentParser(description="Convert Text to Phone IDs using an existing Phoneset.")
    parser.add_argument("--mlf", required=True, help="Path to clean MLF text")
    parser.add_argument("--lexicon", required=True, help="Path to merged lexicon")
    parser.add_argument("--phoneset", required=True, help="Path to your EXISTING phoneset file")
    parser.add_argument("--out_labels", required=True, help="Path to save final phone ID labels")
    
    args = parser.parse_args()
    
    phone2id = load_existing_phoneset(args.phoneset)
    lexicon = load_lexicon(args.lexicon)
    process_mlf_to_phone_ids(args.mlf, lexicon, phone2id, args.out_labels)

if __name__ == "__main__":
    main()