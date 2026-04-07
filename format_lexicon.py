import argparse
import re
import sys

def parse_engine_line(line):
    """
    解析逻辑：
    1. 查找所有 [=( 和 ) 之间的音素块。
    2. 查找所有单词块（在 [ 之前的字符）。
    3. 合并单词块，合并音素块。
    """
    line = line.strip()
    if not line:
        return None

    # 1. 提取所有单词部分 (在 [ 之前的字符)
    # 使用正则寻找 [ 之前的内容，同时考虑 * 分隔的情况
    word_parts = re.findall(r'([^\[\*]+)\[', line)
    if not word_parts:
        # 处理没有括号的简单行 (如图片中某些行)
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            return f"{parts[0]}\t{parts[1]}"
        return None

    # 合并单词部分
    full_word = "".join(word_parts)

    # 2. 提取所有音素部分 (在 (( 和 ) 之间的内容)
    # 正则解释：提取所有 (( 和 ) 之间的字符
    phone_blocks = re.findall(r'\(\((.*?)\)', line)
    
    # 清洗提取出来的音素块：移除数字重音标记，合并为空格分隔的序列
    all_phones = []
    for block in phone_blocks:
        # 移除可能残留在块内的重音标记数字
        clean_block = re.sub(r'\)\d', '', block).strip()
        if clean_block:
            all_phones.append(clean_block)
    
    full_phones = " ".join(all_phones)
    # 进一步确保音素之间只有一个空格
    full_phones = " ".join(full_phones.split())

    return f"{full_word}\t{full_phones}"

def process_lexicon(input_path, output_path):
    print(f"Parsing complex lexicon: {input_path}")
    count = 0
    
    with open(input_path, 'r', encoding='utf-8') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:
        for line in fin:
            result = parse_engine_line(line)
            if result:
                fout.write(result + '\n')
                count += 1
                
    print(f"Success: Processed {count} lines into clean Word-Tab-Phone format.")

def main():
    parser = argparse.ArgumentParser(description="Convert complex engine lexicon to clean Tab format.")
    parser.add_argument("--input", required=True, help="Path to the complex lexicon file")
    parser.add_argument("--output", required=True, help="Path to save the clean lexicon_final.txt")
    
    args = parser.parse_args()
    process_lexicon(args.input, args.output)

if __name__ == "__main__":
    main()