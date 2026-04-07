import argparse
import re
import os

def clean_dictionary(input_dict, output_dict):
    print(f"Reading raw dictionary: {input_dict}")
    
    valid_count = 0
    error_count = 0
    
    with open(input_dict, 'r', encoding='utf-8') as fin, \
         open(output_dict, 'w', encoding='utf-8') as fout:
             
        for line in fin:
            line = line.strip()
            if not line:
                continue
                
            # 现有的格式是以逗号分隔的，例如: aac,n,,((aaw)1) ((aaw ds)0),,
            parts = line.split(',')
            
            # 确保至少有足够的列来提取单词和发音
            if len(parts) < 4:
                error_count += 1
                continue
                
            word = parts[0].strip()
            raw_pron = parts[3].strip()
            
            # 使用正则表达式提取内层括号里的纯音素。
            # 匹配 ((...)) 中间的内容，忽略外面的声调数字
            # 例如 "((aaw)1) ((aaw ds)0)" 会被提取为 ['aaw', 'aaw ds']
            phoneme_groups = re.findall(r'\(\((.*?)\)', raw_pron)
            
            if not phoneme_groups:
                error_count += 1
                continue
                
            # 将提取出的多个音素组用空格拼接成一个完整的字符串
            clean_phonemes = " ".join(phoneme_groups)
            
            # 写入最终的标准格式: word \t phon1 phon2
            fout.write(f"{word}\t{clean_phonemes}\n")
            valid_count += 1

    print("\nDictionary formatting complete!")
    print(f"Saved clean dictionary to: {output_dict}")
    print(f"Successfully converted: {valid_count} words.")
    if error_count > 0:
        print(f"Skipped {error_count} malformed lines.")

def main():
    parser = argparse.ArgumentParser(description="Convert complex dictionary to clean word\\tphonemes format.")
    parser.add_argument("--input_dict", required=True, help="Path to the raw dictionary")
    parser.add_argument("--output_dict", required=True, help="Path to save the clean dictionary")
    
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(args.output_dict), exist_ok=True)
    clean_dictionary(args.input_dict, args.output_dict)

if __name__ == "__main__":
    main()