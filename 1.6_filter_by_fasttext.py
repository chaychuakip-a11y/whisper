import argparse
import sys
import os

try:
    import fasttext
except ImportError:
    print("Error: 请先运行 'pip install fasttext' 安装依赖。")
    sys.exit(1)

# 压制 FastText 加载模型时的 C++ 警告输出
fasttext.FastText.eprint = lambda x: None

def filter_by_fasttext(input_file, output_file, model_path, target_lang):
    print(f"Loading FastText offline neural model from: {model_path}")
    if not os.path.exists(model_path):
        print(f"Error: 找不到离线模型文件 {model_path}。请先使用 wget 下载。")
        sys.exit(1)

    # 加载离线语言模型
    model = fasttext.load_model(model_path)
    
    # FastText 的输出标签格式为 "__label__语种代码"，例如 "__label__hu"
    target_label = f"__label__{target_lang}"
    
    print(f"Target language label: {target_label}")
    print(f"Reading from: {input_file}")

    kept_count = 0
    dropped_count = 0

    with open(input_file, 'r', encoding='utf-8') as fin, open(output_file, 'w', encoding='utf-8') as fout:
        for line in fin:
            if not line.strip():
                continue
            
            parts = line.strip().split('\t', 1)
            if len(parts) != 2:
                continue
                
            wavid, text = parts
            
            # FastText 预测时要求输入文本不能包含换行符
            clean_text = text.replace('\n', ' ').strip()
            
            if not clean_text:
                continue

            # k=1 表示只返回概率最高的一个语种
            predictions, probabilities = model.predict(clean_text, k=1)
            pred_label = predictions[0]

            if pred_label == target_label:
                fout.write(line)
                kept_count += 1
            else:
                dropped_count += 1

    print(f"\nNeural Language Filtering complete!")
    print(f"Saved to: {output_file}")
    print(f"Total Kept: {kept_count} lines")
    print(f"Total Dropped: {dropped_count} lines")

def main():
    parser = argparse.ArgumentParser(description="Filter MLF text using FastText offline neural language model.")
    parser.add_argument("--input_mlf", required=True, help="Path to the input MLF file")
    parser.add_argument("--output_mlf", required=True, help="Path to save the filtered MLF file")
    parser.add_argument("--model_path", required=True, help="Path to the downloaded lid.176.bin model")
    parser.add_argument("--lan", required=True, default="hu", help="Target language code (e.g., 'hu')")

    args = parser.parse_args()
    filter_by_fasttext(args.input_mlf, args.output_mlf, args.model_path, args.lan)

if __name__ == "__main__":
    main()