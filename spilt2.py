import csv
import os
from collections import OrderedDict

def split_train_csv(input_file):
    # 检查文件是否存在
    if not os.path.exists(input_file):
        print(f"错误：文件 '{input_file}' 不存在！")
        return
        
    print(f"开始处理文件：{input_file}")
    
    # 存储唯一的SMILES和蛋白质序列
    unique_smiles = OrderedDict()
    unique_proteins = OrderedDict()
    # 存储交互关系
    interactions = []
    
    try:
        # 尝试打开文件，读取前几行以确定格式
        with open(input_file, 'r', encoding='utf-8') as f:
            first_lines = [next(f) for _ in range(3)]
            
        # 检查分隔符
        delimiter = '\t' if '\t' in first_lines[0] else ','
        print(f"检测到分隔符: '{delimiter}'")
        
        # 重新打开文件进行完整处理
        with open(input_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter=delimiter)
            # 跳过标题行
            header = next(reader)
            print(f"标题行: {header}")
            
            row_count = 0
            valid_count = 0
            
            for row in reader:
                row_count += 1
                if len(row) < 3:
                    if row_count <= 5:  # 只打印前几行错误
                        print(f"警告: 行 {row_count} 列数不足: {row}")
                    continue
                    
                smi = row[0].strip()
                prot = row[1].strip()
                label = row[2].strip()
                
                # 检查标签是否有效 - 修改为同时接受整数和浮点数格式
                if label not in ('0', '1', '0.0', '1.0'):
                    if valid_count < 5:  # 只打印前几行错误
                        print(f"警告: 行 {row_count} 标签无效: {label}")
                    continue
                
                # 标准化标签为0或1
                norm_label = '0' if label in ('0', '0.0') else '1'
                    
                valid_count += 1
                
                # 添加到唯一集合
                if smi and smi not in unique_smiles:
                    unique_smiles[smi] = None
                if prot and prot not in unique_proteins:
                    unique_proteins[prot] = None
                    
                # 保存交互关系
                interactions.append((smi, prot, norm_label))
                
                # 打印处理进度
                if valid_count % 1000 == 0:
                    print(f"已处理 {valid_count} 个有效行...")
        
        print(f"共读取 {row_count} 行，其中有效行 {valid_count} 行")
    
    except Exception as e:
        print(f"处理文件时出错: {str(e)}")
        return
    
    # 输出目录检查
    output_dir = os.path.dirname(input_file)
    if not output_dir:
        output_dir = '.'
    
    # 写入smiles.csv
    smiles_list = list(unique_smiles.keys())
    try:
        with open(os.path.join(output_dir, 'smiles.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'smiles'])
            for idx, smi in enumerate(smiles_list):
                writer.writerow([idx, smi])
    except Exception as e:
        print(f"写入smiles.csv时出错: {str(e)}")
    
    # 写入sequence.csv
    proteins_list = list(unique_proteins.keys())
    try:
        with open(os.path.join(output_dir, 'sequence.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'sequence'])
            for idx, prot in enumerate(proteins_list):
                writer.writerow([idx, prot])
    except Exception as e:
        print(f"写入sequence.csv时出错: {str(e)}")
    
    # 创建映射字典
    smiles_map = {smi: idx for idx, smi in enumerate(smiles_list)}
    protein_map = {prot: idx for idx, prot in enumerate(proteins_list)}
    
    # 写入samples.csv
    try:
        with open(os.path.join(output_dir, 'samples.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['smiles', 'sequence', 'interactions'])
            for smi, prot, label in interactions:
                # 确保SMILES和蛋白质在映射中存在
                if smi in smiles_map and prot in protein_map:
                    writer.writerow([smiles_map[smi], protein_map[prot], label])
    except Exception as e:
        print(f"写入samples.csv时出错: {str(e)}")
    
    # 打印统计信息
    print(f"处理完成！共处理 {len(interactions)} 个相互作用对")
    print(f"生成 {len(smiles_list)} 个唯一SMILES (smiles.csv)")
    print(f"生成 {len(proteins_list)} 个唯一蛋白质序列 (sequence.csv)")
    print(f"生成 {len(interactions)} 个交互关系 (samples.csv)")

if __name__ == "__main__":
    # 修正路径 - 使用相对路径访问同级train目录下的文件
    input_csv = os.path.join(os.path.dirname(__file__), 'valid', 'val.csv')
    print(f"输入文件路径: {input_csv}")
    split_train_csv(input_csv) 