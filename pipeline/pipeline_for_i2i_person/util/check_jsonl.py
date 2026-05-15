import json
import re

in_path = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/data/caption_0611_test.jsonl"
out_path = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/data/caption_0611_test_check.jsonl"

errors=[]
count = 0
kept = 0
pattern = re.compile(r"<\|image_(\d+)\|>")

with open(in_path, 'r', encoding='utf-8') as file, \
    open(out_path, 'w', encoding='utf-8') as fw:
    for line_no, line in enumerate(file, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append((line_no, "JSON decode error", str(e)))
            continue

        imgs = rec.get("input_images", [])
        instr = rec.get("instruction", "")

        found = sorted({int(i) for i in pattern.findall(instr)})
        expected = list(range(1, len(imgs) + 1))
        missing = [i for i in expected if i not in found]
        missing.append(i for i in found if i not in expected)

        if found != expected:
            count+=1
        else:
            fw.write(line + "\n")
            kept += 1

print(count,"cccccccccccccccccccccccccc")
print(kept,"keptkeptkept")