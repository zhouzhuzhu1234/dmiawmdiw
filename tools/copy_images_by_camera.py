import os
import re
import shutil
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from threading import Thread

# 匹配文件名末尾的相机编号 _01/_02/_04/_05，跳过 _03
PATTERN = re.compile(r"^(.*?)(01|02|04|05)(\.[^.]+)$", re.IGNORECASE)
TARGET_SUFFIXES = {"01", "02", "04", "05"}
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')


class CopyImagesApp:
    def __init__(self, root):
        self.root = root
        self.root.title("图片按相机分类复制工具")
        self.root.geometry("720x580")
        self.root.resizable(True, True)

        # 主框架
        main_frame = ttk.Frame(root, padding=15)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # ===== 输入路径 =====
        ttk.Label(main_frame, text="输入路径（条码文件夹根目录）:", font=("", 10)).pack(anchor=tk.W)
        input_frame = ttk.Frame(main_frame)
        input_frame.pack(fill=tk.X, pady=(3, 10))
        self.input_var = tk.StringVar()
        self.input_entry = ttk.Entry(input_frame, textvariable=self.input_var, font=("", 9))
        self.input_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(input_frame, text="浏览...", command=self.browse_input, width=8).pack(side=tk.LEFT, padx=(6, 0))

        # ===== 输出路径 =====
        ttk.Label(main_frame, text="输出路径（复制目标目录）:", font=("", 10)).pack(anchor=tk.W)
        output_frame = ttk.Frame(main_frame)
        output_frame.pack(fill=tk.X, pady=(3, 15))
        self.output_var = tk.StringVar()
        self.output_entry = ttk.Entry(output_frame, textvariable=self.output_var, font=("", 9))
        self.output_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(output_frame, text="浏览...", command=self.browse_output, width=8).pack(side=tk.LEFT, padx=(6, 0))

        # ===== 勾选框 =====
        check_frame = ttk.LabelFrame(main_frame, text="复制选项", padding=10)
        check_frame.pack(fill=tk.X, pady=(0, 15))

        self.copy_raw_var = tk.BooleanVar(value=True)
        self.copy_result_var = tk.BooleanVar(value=False)
        self.copy_ng_var = tk.BooleanVar(value=False)

        ttk.Checkbutton(check_frame, text="复制原图（raw 文件夹）", variable=self.copy_raw_var, onvalue=True, offvalue=False).pack(anchor=tk.W, pady=(0, 5))
        ttk.Checkbutton(check_frame, text="复制结果图（result 文件夹）", variable=self.copy_result_var, onvalue=True, offvalue=False).pack(anchor=tk.W, pady=(0, 5))
        ttk.Checkbutton(check_frame, text="复制NG图（ng 文件夹）", variable=self.copy_ng_var, onvalue=True, offvalue=False).pack(anchor=tk.W)

        # ===== 说明 =====
        info_label = ttk.Label(main_frame, text="说明：自动遍历输入路径下所有条码文件夹，将其 raw/、result/ 和/或 ng/ 中的图片按相机编号（01/02/04/05，跳过03）复制到输出目录的对应子文件夹中。", foreground="gray", wraplength=670, font=("", 8))
        info_label.pack(anchor=tk.W, pady=(0, 10))

        # ===== 开始按钮 =====
        self.start_btn = ttk.Button(main_frame, text="开始复制", command=self.start_copy)
        self.start_btn.pack(pady=(0, 10))

        # ===== 进度条 =====
        self.progress_var = tk.IntVar()
        self.progress_bar = ttk.Progressbar(main_frame, variable=self.progress_var, mode='determinate')
        self.progress_bar.pack(fill=tk.X, pady=(0, 5))

        # ===== 日志区域 =====
        ttk.Label(main_frame, text="日志:").pack(anchor=tk.W)
        log_frame = ttk.Frame(main_frame)
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.log_text = tk.Text(log_frame, wrap=tk.WORD, font=("Consolas", 9), bg="#1e1e1e", fg="#d4d4d4", insertbackground="white")
        scrollbar = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def log(self, msg: str):
        """在日志区域追加一条消息，自动滚动到底部。"""
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.root.update_idletasks()

    def browse_input(self):
        path = filedialog.askdirectory(title="选择条码文件夹根目录（如 20260513）")
        if path:
            self.input_var.set(path)

    def browse_output(self):
        path = filedialog.askdirectory(title="选择图片复制目标目录")
        if path:
            self.output_var.set(path)

    def start_copy(self):
        input_root = self.input_var.get().strip()
        output_root = self.output_var.get().strip()

        if not input_root:
            messagebox.showwarning("缺少路径", "请先选择输入路径。")
            return
        if not output_root:
            messagebox.showwarning("缺少路径", "请先选择输出路径。")
            return
        if not os.path.isdir(input_root):
            messagebox.showerror("路径无效", f"输入路径不存在或不是目录:\n{input_root}")
            return
        if not os.path.isdir(output_root):
            messagebox.showerror("路径无效", f"输出路径不存在或不是目录:\n{output_root}")
            return
        if not self.copy_raw_var.get() and not self.copy_result_var.get() and not self.copy_ng_var.get():
            messagebox.showwarning("未选择类型", "请至少勾选一种复制类型（原图、结果图或NG图）。")
            return

        # 在后台线程执行复制，避免阻塞 UI
        self.start_btn.configure(state=tk.DISABLED)
        self.log_text.delete("1.0", tk.END)
        thread = Thread(target=self.run_copy, args=(input_root, output_root), daemon=True)
        thread.start()

    def run_copy(self, input_root: str, output_root: str):
        copy_raw = self.copy_raw_var.get()
        copy_result = self.copy_result_var.get()
        copy_ng = self.copy_ng_var.get()

        # 收集所有条码文件夹（含有 raw/、result/ 或 ng/ 子目录的文件夹）
        barcode_dirs = []
        for entry in sorted(os.listdir(input_root)):
            entry_path = os.path.join(input_root, entry)
            if not os.path.isdir(entry_path):
                continue
            has_raw = os.path.isdir(os.path.join(entry_path, "raw"))
            has_result = os.path.isdir(os.path.join(entry_path, "result"))
            has_ng = os.path.isdir(os.path.join(entry_path, "ng"))
            if has_raw or has_result or has_ng:
                barcode_dirs.append((entry_path, entry, has_raw, has_result, has_ng))

        if not barcode_dirs:
            self.root.after(0, lambda: self.log("未找到任何条码文件夹（需包含 raw/、result/ 或 ng/ 子目录）。"))
            self.root.after(0, lambda: self.start_btn.configure(state=tk.NORMAL))
            return

        self.root.after(0, lambda: self.log(f"找到 {len(barcode_dirs)} 个条码文件夹\n"))

        # 创建输出子目录
        for suffix in TARGET_SUFFIXES:
            os.makedirs(os.path.join(output_root, suffix), exist_ok=True)

        total_copied = 0
        total_skipped = 0
        total_tasks = 0

        # 先计算总任务数（用于进度条）
        for barcode_path, _, has_raw, has_result, has_ng in barcode_dirs:
            if copy_raw and has_raw:
                total_tasks += len(os.listdir(os.path.join(barcode_path, "raw")))
            if copy_result and has_result:
                total_tasks += len(os.listdir(os.path.join(barcode_path, "result")))
            if copy_ng and has_ng:
                total_tasks += len(os.listdir(os.path.join(barcode_path, "ng")))
        self.root.after(0, lambda: self.progress_bar.configure(maximum=max(total_tasks, 1)))

        processed = 0
        for barcode_path, barcode_name, has_raw, has_result, has_ng in barcode_dirs:
            # ------------- 处理 raw -------------
            if copy_raw and has_raw:
                raw_dir = os.path.join(barcode_path, "raw")
                self.root.after(0, lambda n=barcode_name: self.log(f"[{n}] 扫描 raw/ ..."))
                for filename in sorted(os.listdir(raw_dir)):
                    if not filename.lower().endswith(IMAGE_EXTENSIONS):
                        continue
                    match = PATTERN.match(filename)
                    if not match:
                        self.root.after(0, lambda f=filename: self.log(f"  跳过未匹配: {f}"))
                        total_skipped += 1
                        continue

                    suffix = match.group(2)
                    self._copy_file(os.path.join(raw_dir, filename),
                                    os.path.join(output_root, suffix, filename),
                                    barcode_name, "raw")
                    total_copied += 1
                    processed += 1
                    self.root.after(0, lambda p=processed: self.progress_var.set(p))

            # ------------- 处理 result -------------
            if copy_result and has_result:
                result_dir = os.path.join(barcode_path, "result")
                self.root.after(0, lambda n=barcode_name: self.log(f"[{n}] 扫描 result/ ..."))
                for filename in sorted(os.listdir(result_dir)):
                    if not filename.lower().endswith(IMAGE_EXTENSIONS):
                        continue
                    match = PATTERN.match(filename)
                    if not match:
                        self.root.after(0, lambda f=filename: self.log(f"  跳过未匹配: {f}"))
                        total_skipped += 1
                        continue

                    suffix = match.group(2)
                    self._copy_file(os.path.join(result_dir, filename),
                                    os.path.join(output_root, suffix, filename),
                                    barcode_name, "result")
                    total_copied += 1
                    processed += 1
                    self.root.after(0, lambda p=processed: self.progress_var.set(p))

            # ------------- 处理 ng -------------
            if copy_ng and has_ng:
                ng_dir = os.path.join(barcode_path, "ng")
                self.root.after(0, lambda n=barcode_name: self.log(f"[{n}] 扫描 ng/ ..."))
                for filename in sorted(os.listdir(ng_dir)):
                    if not filename.lower().endswith(IMAGE_EXTENSIONS):
                        continue
                    match = PATTERN.match(filename)
                    if not match:
                        self.root.after(0, lambda f=filename: self.log(f"  跳过未匹配: {f}"))
                        total_skipped += 1
                        continue

                    suffix = match.group(2)
                    self._copy_file(os.path.join(ng_dir, filename),
                                    os.path.join(output_root, suffix, filename),
                                    barcode_name, "ng")
                    total_copied += 1
                    processed += 1
                    self.root.after(0, lambda p=processed: self.progress_var.set(p))

        self.root.after(0, lambda: self.log(f"\n===== 完成 ====="))
        self.root.after(0, lambda: self.log(f"复制成功: {total_copied} 张图片"))
        if total_skipped > 0:
            self.root.after(0, lambda: self.log(f"跳过: {total_skipped} 张（文件名未匹配或非目标相机）"))
        self.root.after(0, lambda: self.start_btn.configure(state=tk.NORMAL))
        self.root.after(0, lambda: messagebox.showinfo("完成", f"复制完成！\n成功: {total_copied} 张\n跳过: {total_skipped} 张"))

    def _copy_file(self, src: str, dst: str, barcode_name: str, folder_type: str):
        """复制单个文件到目标路径，同名直接覆盖。"""
        try:
            shutil.copy2(src, dst)
            cam_dir = os.path.basename(os.path.dirname(dst))
            self.root.after(0, lambda s=os.path.basename(src), c=cam_dir: self.log(f"  ✓ {s} -> {c}/"))
        except Exception as e:
            self.root.after(0, lambda s=src, e=e: self.log(f"  ✗ 复制失败: {s} - {e}"))


if __name__ == "__main__":
    root = tk.Tk()
    app = CopyImagesApp(root)
    root.mainloop()