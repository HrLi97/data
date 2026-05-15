import json
import ijson
file_path = "/mnt/cfs/shanhai/lihaoran/data/opens2v/mask_and_bbox/total_part1.json"
# with open(file_path, "r", encoding="utf-8") as f:
#     # 直接读第一行
#     line = f.readline().strip()
#     # 如果第一行可能是空行，可做个小判断：
#     while line == "":
#         line = f.readline().strip()

#     # 解析并打印
#     obj = json.loads(line)
#     print("这一行的完整内容：", obj)
#     print("字段列表(keys)：", list(obj.keys()))

with open(file_path, "r", encoding="utf-8") as f:
    header = f.read(500)
print(header)

with open(file_path, "rb") as f:
    # kvitems(f, "") 会在遇到每个根级 key 对应的 value 解析完毕时 yield
    for key, obj in ijson.kvitems(f, ""):
        print("第一个顶级键：", key)
        print("对应对象的字段：", list(obj.keys()))
        break


