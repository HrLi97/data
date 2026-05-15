import os
import json
import csv

def dump_subject_driven_jsonl(root_dir, jsonl_path):

    with open(jsonl_path, 'w') as fw:
        for subdir in sorted(os.listdir(root_dir)):
            dirpath = os.path.join(root_dir, subdir)
            if not os.path.isdir(dirpath):
                continue

            refs = []
            gts  = []
            for fn in sorted(os.listdir(dirpath)):
                if fn.startswith("ref_") and fn.lower().endswith(".jpg"):
                    refs.append(os.path.join(dirpath, fn))
                elif fn.startswith("gt_") and fn.lower().endswith(".jpg"):
                    gts.append(os.path.join(dirpath, fn))

            if len(refs) < 2 or not gts:
                continue

            for gt_path in gts:
                record = {
                    "task_type": "subject-driven",
                    "instruction": "",
                    "input_images": refs,
                    "output_image": gt_path
                }
                fw.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"已写入 {jsonl_path}")

def dump_subject_driven_csv(root_dir, csv_path):

    for subdir in sorted(os.listdir(root_dir)):
        dirpath = os.path.join(root_dir, subdir)
        if not os.path.isdir(dirpath):
            continue

        refs = []
        gts  = []
        for fn in sorted(os.listdir(dirpath)):
            if fn.startswith("ref_") and fn.lower().endswith(".jpg"):
                refs.append(os.path.join(dirpath, fn))
            elif fn.startswith("gt_") and fn.lower().endswith(".jpg"):
                gts.append(os.path.join(dirpath, fn))

        if len(refs) < 2 or not gts:
            continue

        for gt_path in gts:
            with open(csv_path, 'a', newline='', encoding='utf-8') as csvfile:
                fieldnames = ["task_type", "instruction", "input_images","output_image"]
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                if not os.path.exists(csv_path):
                    writer.writerow(fieldnames)
                else:
                    print(gt_path,"gt_pathgt_pathgt_path")
                    print(refs,"refsrefsrefsrefs")
                    writer.writerow(["subject-driven","", refs, gt_path])

    print(f"已写入 {csv_path}")
    

def dump_subject_driven_csv2(root_dir, csv_path):
    fieldnames = ["task_type", "instruction", "input_images", "output_image"]

    with open(csv_path, mode="w", encoding="utf-8-sig", newline="") as fw:
        writer = csv.DictWriter(fw, fieldnames=fieldnames)
        writer.writeheader()

        for subdir in sorted(os.listdir(root_dir)):
            dirpath = os.path.join(root_dir, subdir)
            if not os.path.isdir(dirpath):
                continue

            refs = []
            gts  = []
            for fn in sorted(os.listdir(dirpath)):
                if fn.startswith("ref_") and fn.lower().endswith(".jpg"):
                    refs.append(os.path.join(dirpath, fn))
                elif fn.startswith("gt_") and fn.lower().endswith(".jpg"):
                    gts.append(os.path.join(dirpath, fn))

            if len(refs) < 2 or not gts:
                continue

            for gt_path in gts:
                record = {
                    "task_type":    "subject-driven",
                    "instruction":  "",
                    "input_images": json.dumps(refs, ensure_ascii=False),
                    "output_image": gt_path
                }
                writer.writerow(record)

if __name__ == "__main__":
    root = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/data/opens2v_total_part2"
    # out_jsonl = os.path.join(root, "subject_driven_pairs.jsonl")
    # out_jsonl = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/data/opens2v_total_part2_build.jsonl"
    out_csv = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/data/opens2v_total_part2_build1.csv"

    # dump_subject_driven_jsonl(root, out_jsonl)
    dump_subject_driven_csv2(root, out_csv)
