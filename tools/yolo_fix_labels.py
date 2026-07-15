"""
修改YOLO标签文件中的类别ID

规则：
- 文件名以 _01 结尾：保持不变
- 其他文件名：所有类别改为 1（screw）
"""

import os
from pathlib import Path


# ============= 配置参数 =============
CONFIG = {
    # 标签文件目录（YOLO格式的.txt文件）
    "labels_dir": r"C:\Users\13455\Desktop\labels",
}


def modify_yolo_labels():
    """
    修改YOLO标签文件
    - 以_01结尾的文件：保持不变
    - 其他文件：所有类别改为1
    """
    labels_dir = CONFIG["labels_dir"]
    labels_path = Path(labels_dir)
    
    if not labels_path.exists():
        print(f"错误: 目录不存在 {labels_dir}")
        return
    
    txt_files = list(labels_path.glob("*.txt"))
    
    if not txt_files:
        print(f"目录中没有找到.txt文件: {labels_dir}")
        return
    
    print("="*50)
    print("YOLO标签类别修改")
    print("="*50)
    print(f"目录: {labels_dir}")
    print(f"找到 {len(txt_files)} 个标签文件")
    print("\n规则:")
    print("  - 文件名以_01结尾: 保持不变")
    print("  - 其他文件名: 所有类别改为1")
    print("-"*50)
    
    unchanged = 0
    modified = 0
    
    for txt_file in txt_files:
        # 检查文件名是否以_01结尾
        is_01_suffix = txt_file.stem.endswith("_01")
        
        try:
            with open(txt_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            if not lines:
                print(f"空文件，跳过: {txt_file.name}")
                continue
            
            new_lines = []
            
            if is_01_suffix:
                # 保持不变
                new_lines = lines
                unchanged += 1
                print(f"保持: {txt_file.name}")
            else:
                # 所有类别改为1
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    
                    parts = line.split()
                    if len(parts) >= 5:
                        parts[0] = "1"  # 将类别改为1
                        new_lines.append(" ".join(parts) + "\n")
                    else:
                        new_lines.append(line + "\n")
                
                # 写回文件
                with open(txt_file, 'w', encoding='utf-8') as f:
                    f.writelines(new_lines)
                
                modified += 1
                print(f"修改: {txt_file.name}")
                
        except Exception as e:
            print(f"错误: {txt_file.name}, {e}")
    
    print("\n" + "="*50)
    print("修改完成")
    print("="*50)
    print(f"保持不变: {unchanged}")
    print(f"已修改: {modified}")
    print(f"总计: {unchanged + modified}")


if __name__ == "__main__":
    modify_yolo_labels()