import csv
import json
import os
import ray
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import ast
import argparse
from accelerate import PartialState
import torch

# model_id = "/home/ubuntu/MyFiles/vllm-qwen/Qwen2.5-VL-32B-Instruct"
# model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
#     model_id, torch_dtype="auto", device_map="auto"
# )

# processor = AutoProcessor.from_pretrained(model_id)

# placeholders = [{"type": "image", "image": "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/test/0604_out/9944637_seg002_crop/ref_1_frame68_body.png"},
#             {"type": "image", "image": "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/test/0604_out/9944637_seg002_crop/ref_2_frame68_body.png"},
#             {"type": "image", "image": "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/test/0604_out/9944637_seg002_crop/orig_frame78_10.png"},]


# question = (
#     "You are a master of image understanding. "
#     "I will give you multiple images. "
#     "Please only analyze the content of the last image and use placeholders to represent the main content. "
#     "The meaning of a placeholder is to replace pronouns in the description, such as people, women, men, etc., "
#     "with <img><|image_id|></img>. "
#     "The reference template for outputting content is as follows: "
#     "<img><|image_1|></img> is located on the left side of <img><|image_2|></img>, and they are standing together in an office setting, looking at a laptop screen."
# )

# messages = [
#                 {"role": "system", "content": "You are a helpful assistant."},
#                 {"role": "user", "content": [
#                     *placeholders,
#                     {"type": "text", "text": question},
#                 ]},
#             ]

# # Preparation for inference
# text = processor.apply_chat_template(
#     messages, tokenize=False, add_generation_prompt=True
# )
# image_inputs, video_inputs = process_vision_info(messages)
# inputs = processor(
#     text=[text],
#     images=image_inputs,
#     videos=video_inputs,
#     padding=True,
#     return_tensors="pt",
# )
# inputs = inputs.to("cuda")

# # Inference
# generated_ids = model.generate(**inputs, max_new_tokens=128)
# generated_ids_trimmed = [
#     out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
# ]
# output_text = processor.batch_decode(
#     generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
# )
# print(output_text)


class Woker:
    def __init__(self):
        min_pixels = 16 * 28 * 28
        max_pixels = 20480 * 28 * 28
        # self.model_id = "/home/ubuntu/MyFiles/vllm-qwen/Qwen2.5-VL-7B-Instruct"
        self.model_id = "/home/ubuntu/MyFiles/vllm-qwen/Qwen2.5-VL-32B-Instruct"
        self.processor = AutoProcessor.from_pretrained(self.model_id,min_pixels=min_pixels, max_pixels=max_pixels)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id, torch_dtype=torch.bfloat16, device_map="auto",attn_implementation="flash_attention_2",
        )

    def __call__(self, item):
        try:
            Caption(item,self.processor,self.model)
        except Exception as e:
            print(f"errorerrorerrorerror : {e}")
        return item

def Caption(item,processor,model):
    face_list = ast.literal_eval(item["face"])
    body_list = ast.literal_eval(item["body"])
    orig_img_path   = item["orig_img"]
    orig10_img_path = item["orig10_img"]

    placeholders = []
    input_images = []
    for idx, body_path in enumerate(body_list, start=1):
        placeholders.append({
            "type": "image",
            "image": body_path,
            "image_id": idx
        })

        input_images.append(body_path)

    placeholders.append({
        "type": "image",
        "image": orig10_img_path
    })

    print(placeholders,"placeholdersplaceholdersplaceholdersplaceholdersplaceholdersplaceholdersplaceholdersplaceholdersv")

    # question = (
    #     "You are an expert in image understanding. "
    #     "I will give you multiple images. "
    #     "Please only analyze the content of the last image and use placeholders to represent the main content. "
    #     # ""
    #     # "Each placeholder should be arranged in order and used only once. The content should be concise and accurate. "
    #     "The meaning of a placeholder is to replace pronouns in the description, such as people, women, men, etc., "
    #     "with <img><|image_id|></img>. "
    #     # "The output should be concise and accurate, describing only the main content without unnecessary embellishments. "
    #     "The output should be concise and accurate, describing only the main content without various symbols. "
    #     "The reference template for outputting content is as follows: "
    #     "Two women walk in the park. The woman on the right is from <img><|image_1|></img>. The woman on the left is from <img><|image_2|></img>."
    # )

    question = (
        "You are an expert in image understanding. "
        # "I will give you a list of images, ordered from first to last. "
        "I will provide you with a list of images from 1 to i+1. "
        "Use placeholders of the form <img><|image_i|></img> to refer exactly to the i-th image in that list. "
        "You must not swap or reuse IDs—you may use each placeholder at most once. "
        "Please only analyze the content of the last image. "
        "The output should be concise and accurate, describing only the main content. "
        "Do not include any extra symbols. "
        "For example, given three images, where the first two are ./ref1.png and ./ref2.png, and the third image in is ./rig_frame99.png, you may say:"
        # "For example, given three images, you might say: "
        "Two women walk in the park. The woman on the right is from <img><|image_1|></img>. "
        "The woman on the left is from <img><|image_2|></img>.”"
    )

    # question = (
    #     "You are a master of image understanding. "
    #     "I will give you multiple images. "
    #     "Please only analyze the content of the last image and use placeholders to represent the main content. "
    #     "The meaning of a placeholder is to replace pronouns in the description, such as people, women, men, etc., "
    #     "with <img><|image_id|></img>. "
    #     "The reference template for outputting content is as follows: "
    #     "<img><|image_1|></img> is located on the left side of <img><|image_2|></img>, and they are standing together in an office setting, looking at a laptop screen."
    # )

    messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": [
                *placeholders,
                {"type": "text", "text": question},
            ]},
        ]

    # Preparation for inference
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to("cuda")

    # Inference
    generated_ids = model.generate(**inputs, max_new_tokens=128)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

    # output_text = "123321"

    output_dict = {
        "task_type": "subject_driven",
        "instruction": output_text[0],
        "input_images": input_images,
        "output_image": orig_img_path
    }

    with open(opt.output_csv_path, "a", encoding="utf-8") as fw:
        fw.write(json.dumps(output_dict, ensure_ascii=False) + "\n")



parser = argparse.ArgumentParser(description='human segmentation')
parser.add_argument('--output_csv_path', default='/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/data/caption_0611_test.jsonl')
parser.add_argument('--input_csv_path', default='/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/data/caption.csv')
parser.add_argument('--is_local', type=bool, default=True)
parser.add_argument("--ray_log_dir", type=str, default="/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/data/ray_log")
opt = parser.parse_args()

if __name__ == '__main__':

    os.makedirs(os.path.dirname(opt.ray_log_dir), exist_ok=True,mode=0o777)

    if opt.is_local:
        samples = list(csv.DictReader(open(opt.input_csv_path, "r", encoding="utf-8-sig")))
        distributed_state = PartialState()
        device_id = distributed_state.local_process_index
        device = f"cuda:{device_id}"
        pred = Woker()
        with distributed_state.split_between_processes(samples, apply_padding=True) as sample:
            for item in sample:
                pred(item)

    else:
        ray.init(
            address="auto",
            # _system_config={
            #     "ray_start_raylet_timeout_s": 3000, 
            # },
            runtime_env={
                "env_vars": {
                    "PYTHONPATH": ":".join([
                        "/home/ubuntu/Grounded-SAM-2",
                        "/home/ubuntu/MyFiles/haoran/code/Data_process_talking",
                    ]),
                    "HF_ENDPOINT": "https://hf-mirror.com",
                    "DEEPFACE_HOME": "/home/ubuntu/MyFiles/haoran/cpk/",
                }
            }
        )

        samples = ray.data.read_csv(opt.input_csv_path)
        predictions = samples.map(
            Woker,
            num_gpus=1,
            concurrency=21,
        )
        predictions.write_csv(opt.ray_log_dir)