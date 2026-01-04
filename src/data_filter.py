import json
import os
from typing import List, Dict, Any

def load_evaluation_data(file_path: str) -> List[Dict[str, Any]]:
    """加载评估数据"""
    data = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line.strip()))
        print(f"成功加载 {len(data)} 条评估数据")
        return data
    except Exception as e:
        print(f"加载评估数据失败: {e}")
        return []

def filter_correct_predictions(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """筛选正确预测的数据"""
    correct_data = []
    for item in data:
        true_label = item.get('true_label')
        predicted_label = item.get('evaluation_result', {}).get('predicted_label')
        
        # 如果真实标签和预测标签一致，则为正确预测
        if true_label is not None and predicted_label is not None and true_label == predicted_label:
            correct_data.append(item)
    
    print(f"筛选出 {len(correct_data)} 条正确预测数据")
    return correct_data

def filter_incorrect_predictions(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """筛选错误预测的数据"""
    incorrect_data = []
    for item in data:
        true_label = item.get('true_label')
        predicted_label = item.get('evaluation_result', {}).get('predicted_label')
        
        # 如果真实标签和预测标签不一致，则为错误预测
        if true_label is not None and predicted_label is not None and true_label != predicted_label:
            incorrect_data.append(item)
    
    print(f"筛选出 {len(incorrect_data)} 条错误预测数据")
    return incorrect_data

def save_data_to_file(data: List[Dict[str, Any]], file_path: str):
    """保存数据到文件"""
    try:
        # 确保目录存在
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f"数据已保存到: {file_path}")
    except Exception as e:
        print(f"保存数据失败: {e}")

def main():
    """主函数"""
    # 输入文件路径
    input_file = "data/critic/gemini-3-flash-preview_evaluations.jsonl"
    
    # 输出文件路径
    output_dir = "data/train_critic"
    pos_file = os.path.join(output_dir, "gemini-3-flash-preview_evaluations_pos.jsonl")
    neg_file = os.path.join(output_dir, "gemini-3-flash-preview_evaluations_neg.jsonl")
    
    print("=" * 50)
    print("开始数据筛选流程")
    print("=" * 50)
    
    # 加载评估数据
    data = load_evaluation_data(input_file)
    if not data:
        print("没有加载到数据，程序退出")
        return
    
    # 筛选正确预测的数据
    correct_data = filter_correct_predictions(data)
    
    # 筛选错误预测的数据
    incorrect_data = filter_incorrect_predictions(data)
    
    # 保存正样本数据
    save_data_to_file(correct_data, pos_file)
    
    # 保存负样本数据
    save_data_to_file(incorrect_data, neg_file)
    
    print("=" * 50)
    print("数据筛选完成")
    print(f"正样本数量: {len(correct_data)}")
    print(f"负样本数量: {len(incorrect_data)}")
    print("=" * 50)

if __name__ == "__main__":
    main()
