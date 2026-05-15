import net
import torch
import os
import sys
sys.path.append("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/AdaFace-master/")
from face_alignment import align
import numpy as np
import cv2
from PIL import Image
import torch.nn.functional as F

adaface_models = {
    # 'ir_50':"pretrained/adaface_ir50_ms1mv2.ckpt",
    'ir_50':"/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/utile/adaface_ir50_ms1mv2.ckpt"
}


def load_pretrained_model(architecture='ir_50'):
    # load model and pretrained statedict
    assert architecture in adaface_models.keys()
    model = net.build_model(architecture)
    statedict = torch.load(adaface_models[architecture])['state_dict']
    model_statedict = {key[6:]:val for key, val in statedict.items() if key.startswith('model.')}
    model.load_state_dict(model_statedict)
    model.eval()
    return model

def to_input(pil_rgb_image):
    np_img = np.array(pil_rgb_image)
    brg_img = ((np_img[:,:,::-1] / 255.) - 0.5) / 0.5
    tensor = torch.tensor([brg_img.transpose(2,0,1)]).float()
    return tensor

if __name__ == '__main__':

    model = load_pretrained_model('ir_50')
    feature, norm = model(torch.randn(2,3,112,112))

    test_image_path = '/home/ubuntu/MyFiles/haoran/code/Data_process_talking/AdaFace-master/face_alignment/test_images'
    features = []
    for fname in sorted(os.listdir(test_image_path)):
        path = os.path.join(test_image_path, fname)
        aligned_rgb_img = align.get_aligned_face(path)
        bgr_tensor_input = to_input(aligned_rgb_img)
        feature, _ = model(bgr_tensor_input)
        features.append(feature)

    similarity_scores = torch.cat(features) @ torch.cat(features).T
    print(similarity_scores)

# 假设 net、adaface_models、load_pretrained_model 已在作用域中
# 假设 to_input 函数可用，或你可以直接复制上面定义的 to_input
class AdaFaceMatcher:
    def __init__(self,
                 architecture: str = 'ir_50',
                 adaface_ckpt: str = None,
                 device: str = None):
        """
        architecture: 对应于 adaface_models 中的 key
        adaface_ckpt: 如果不传，将从 adaface_models[architecture] 读取
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        # 1) 加载模型
        if adaface_ckpt is None:
            adaface_ckpt = adaface_models[architecture]
        self.model = load_pretrained_model(architecture).to(self.device)
        self.model.eval()

    def _preprocess(self, img_bgr: np.ndarray) -> torch.Tensor:
        """
        接受 OpenCV BGR ndarray，返回 [1,3,112,112] Tensor
        """
        # BGR -> RGB -> PIL
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(img_rgb)
        # to_input 会做归一化并转成 Tensor
        tensor = to_input(pil).to(self.device)  # [1,3,112,112]
        return tensor

    def get_embedding(self, img_bgr: np.ndarray) -> torch.Tensor:
        """
        返回 L2 正则化后的特征向量 [1, C]
        """
        inp = self._preprocess(img_bgr)
        with torch.no_grad():
            feat, _ = self.model(inp)       # feat: [1, C]
        feat = F.normalize(feat, p=2, dim=1)
        return feat

    def predict_similarity(self,
                           img1_bgr: np.ndarray,
                           img2_bgr: np.ndarray) -> float:
        """
        计算两张人脸 crop 的余弦相似度，返回标量 float
        """
        e1 = self.get_embedding(img1_bgr)   # [1,C]
        e2 = self.get_embedding(img2_bgr)   # [1,C]
        # 余弦相似度即点积（因已归一化）
        sim = (e1 @ e2.T).item()
        return sim


        
    

