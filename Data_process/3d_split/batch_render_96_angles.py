#!/usr/bin/env python3
"""
批量渲染所有模型的 96 个标准视角图像
"""

import os
import sys
import argparse
from pathlib import Path

# 导入主渲染函数
from render_96_angles import render_96_angles


def find_all_models(base_path):
    """
    查找所有包含 point_cloud 目录的模型
    """
    models = []
    base = Path(base_path)
    
    for item in base.iterdir():
        if item.is_dir():
            pc_dir = item / "point_cloud"
            if pc_dir.exists():
                models.append(str(item))
    
    return sorted(models)


def batch_render(models_dir, output_base=None, **render_kwargs):
    """
    批量渲染所有模型
    """
    models = find_all_models(models_dir)
    
    if not models:
        print(f"在 {models_dir} 中未找到任何模型")
        return
    
    print(f"找到 {len(models)} 个模型:")
    for m in models:
        print(f"  - {os.path.basename(m)}")
    print()
    
    results = []
    for idx, model_path in enumerate(models):
        model_name = os.path.basename(model_path)
        print(f"\n{'='*60}")
        print(f"[{idx+1}/{len(models)}] 处理模型: {model_name}")
        print(f"{'='*60}")
        
        if output_base:
            output_dir = os.path.join(output_base, model_name)
        else:
            output_dir = os.path.join(model_path, "render_96_angles")
        
        try:
            metadata = render_96_angles(
                model_path=model_path,
                output_dir=output_dir,
                **render_kwargs
            )
            results.append({
                "model": model_name,
                "status": "success",
                "output_dir": output_dir
            })
        except Exception as e:
            print(f"错误: {e}")
            results.append({
                "model": model_name,
                "status": "failed",
                "error": str(e)
            })
    
    # 打印汇总
    print(f"\n{'='*60}")
    print("批量渲染完成汇总:")
    print(f"{'='*60}")
    success = sum(1 for r in results if r["status"] == "success")
    print(f"成功: {success}/{len(results)}")
    
    for r in results:
        status = "✓" if r["status"] == "success" else "✗"
        print(f"  {status} {r['model']}")
        if r["status"] == "failed":
            print(f"      错误: {r['error']}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="批量渲染所有模型的 96 个标准视角图像")
    parser.add_argument("--models_dir", "-m", type=str, required=True,
                        help="包含所有模型的目录")
    parser.add_argument("--output_base", "-o", type=str, default=None,
                        help="输出基础目录 (默认: 每个模型目录下)")
    parser.add_argument("--width", "-W", type=int, default=512,
                        help="输出图像宽度")
    parser.add_argument("--height", "-H", type=int, default=512,
                        help="输出图像高度")
    parser.add_argument("--sh_degree", type=int, default=3,
                        help="球谐函数阶数")
    parser.add_argument("--white_background", "-w", action="store_true",
                        help="使用白色背景")
    
    args = parser.parse_args()
    
    batch_render(
        models_dir=args.models_dir,
        output_base=args.output_base,
        width=args.width,
        height=args.height,
        sh_degree=args.sh_degree,
        white_background=args.white_background
    )


if __name__ == "__main__":
    main()
