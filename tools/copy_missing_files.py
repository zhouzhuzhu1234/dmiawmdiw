import os
import shutil

source_base = r'C:\Users\13455\Desktop\新建文件夹'
labelme_dir = 'labelme'

# 缺失的 train 文件 (74个)
train_files = [
    'ERROR_202605071134_001_01.jpg', 'ERROR_202605071134_002_01.jpg',
    'ERROR_202605071134_002_04.jpg', 'ERROR_202605071134_003_01.jpg',
    'ERROR_202605071134_004_04.jpg', 'ERROR_202605071134_005_04.jpg',
    'ERROR_202605071134_006_01.jpg', 'ERROR_202605071134_006_04.jpg',
    'ERROR_202605071134_007_01.jpg', 'ERROR_202605071134_007_04.jpg',
    'ERROR_202605071134_008_01.jpg', 'ERROR_202605071134_008_04.jpg',
    'ERROR_202605071134_009_01.jpg', 'ERROR_202605071134_009_04.jpg',
    'ERROR_202605071134_010_01.jpg', 'ERROR_202605071134_010_04.jpg',
    'ERROR_202605071134_101_01.jpg', 'ERROR_202605071134_101_04.jpg',
    'ERROR_202605071134_102_04.jpg', 'ERROR_202605071134_103_01.jpg',
    'ERROR_202605071134_106_01.jpg', 'ERROR_202605071134_107_01.jpg',
    'ERROR_202605071134_109_01.jpg', 'ERROR_202605071134_110_01.jpg',
    'ERROR_202605071134_111_01.jpg', 'ERROR_202605071134_201_01.jpg',
    'ERROR_202605071134_202_01.jpg', 'ERROR_202605071134_203_01.jpg',
    'ERROR_202605071134_204_01.jpg', 'ERROR_202605071134_205_01.jpg',
    'ERROR_202605071134_206_01.jpg', 'ERROR_202605071134_210_01.jpg',
    'ERROR_202605071134_212_01.jpg', 'ERROR_202605071134_301_01.jpg',
    'ERROR_202605071134_302_01.jpg', 'ERROR_202605071134_304_01.jpg',
    'ERROR_202605071134_305_01.jpg', 'ERROR_202605071134_306_01.jpg',
    'ERROR_202605071134_307_01.jpg', 'ERROR_202605071134_308_01.jpg',
    'ERROR_202605071134_309_01.jpg', 'ERROR_202605071134_310_01.jpg',
    'ERROR_202605071134_310_05.jpg', 'ERROR_202605071134_401_01.jpg',
    'ERROR_202605071134_401_05.jpg', 'ERROR_202605071134_402_01.jpg',
    'ERROR_202605071134_402_05.jpg', 'ERROR_202605071134_403_01.jpg',
    'ERROR_202605071134_403_05.jpg', 'ERROR_202605071134_404_01.jpg',
    'ERROR_202605071134_405_01.jpg', 'ERROR_202605071134_405_05.jpg',
    'ERROR_202605071134_406_01.jpg', 'ERROR_202605071134_406_05.jpg',
    'ERROR_202605071134_407_01.jpg', 'ERROR_202605071134_407_05.jpg',
    'ERROR_202605071134_408_01.jpg', 'ERROR_202605071134_408_05.jpg',
    'ERROR_202605071134_409_01.jpg', 'ERROR_202605071134_409_05.jpg',
    'ERROR_202605071134_410_01.jpg', 'ERROR_202605071134_5001_05.jpg',
    'ERROR_202605071134_5002_05.jpg', 'ERROR_202605071134_5003_05.jpg',
    'ERROR_202605071134_5005_05.jpg', 'ERROR_202605071134_5007_05.jpg',
    'ERROR_202605071134_5009_05.jpg', 'ERROR_202605071134_5010_05.jpg',
    'ERROR_202605071134_5101_05.jpg', 'ERROR_202605071134_5102_05.jpg',
    'ERROR_202605071134_5103_05.jpg', 'ERROR_202605071134_5104_05.jpg',
    'ERROR_202605071134_5106_05.jpg', 'ERROR_202605071134_5107_05.jpg',
]

# 缺失的 val 文件 (19个)
val_files = [
    'ERROR_202605071134_003_04.jpg', 'ERROR_202605071134_004_01.jpg',
    'ERROR_202605071134_005_01.jpg', 'ERROR_202605071134_102_01.jpg',
    'ERROR_202605071134_104_01.jpg', 'ERROR_202605071134_105_01.jpg',
    'ERROR_202605071134_108_01.jpg', 'ERROR_202605071134_207_01.jpg',
    'ERROR_202605071134_208_01.jpg', 'ERROR_202605071134_209_01.jpg',
    'ERROR_202605071134_211_01.jpg', 'ERROR_202605071134_303_01.jpg',
    'ERROR_202605071134_309_05.jpg', 'ERROR_202605071134_404_05.jpg',
    'ERROR_202605071134_410_05.jpg', 'ERROR_202605071134_5004_05.jpg',
    'ERROR_202605071134_5006_05.jpg', 'ERROR_202605071134_5008_05.jpg',
    'ERROR_202605071134_5105_05.jpg',
]

all_jpg_names = train_files + val_files

# 收集源目录中所有可用文件
available = {}
for root, dirs, files in os.walk(source_base):
    for f in files:
        # 只用 basename（不含扩展名）做key
        base = os.path.splitext(f)[0]
        available[base] = os.path.join(root, f)

print(f"源目录中共找到 {len(available)} 个文件（去扩展名后）")
print()

# 遍历并复制
copied_files = []
not_found_files = []
skipped_exist = 0

for jpg_name in all_jpg_names:
    base_name = os.path.splitext(jpg_name)[0]
    
    # 检查 jpg
    if base_name in available:
        src = available[base_name]
        dst = os.path.join(labelme_dir, jpg_name)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
            copied_files.append(jpg_name)
        else:
            skipped_exist += 1
    else:
        not_found_files.append(jpg_name)
    
    # 检查 json
    json_name = base_name + '.json'
    if base_name in available:
        # JSON 和 JPG 在同一个目录，key相同
        src_json = os.path.join(os.path.dirname(available[base_name]), json_name)
        if os.path.exists(src_json):
            dst_json = os.path.join(labelme_dir, json_name)
            if not os.path.exists(dst_json):
                shutil.copy2(src_json, dst_json)
                copied_files.append(json_name)
        else:
            # JSON不存在，尝试搜索
            pass

# 对没有json的，再搜一遍
for jpg_name in all_jpg_names:
    base_name = os.path.splitext(jpg_name)[0]
    json_name = base_name + '.json'
    dst_json = os.path.join(labelme_dir, json_name)
    if not os.path.exists(dst_json):
        if base_name in available:
            # 尝试在同一个目录找json
            dir_of_jpg = os.path.dirname(available[base_name])
            json_path = os.path.join(dir_of_jpg, json_name)
            if os.path.exists(json_path):
                shutil.copy2(json_path, dst_json)
                copied_files.append(json_name)

print(f"新复制文件数: {len(copied_files)}")
print(f"已存在跳过: {skipped_exist}")
print(f"未找到的 jpg: {len(not_found_files)}")
if not_found_files:
    print("未找到的文件列表:")
    for f in not_found_files:
        print(f"  {f}")