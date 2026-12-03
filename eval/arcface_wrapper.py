import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _legacy_project_root():
    value = os.environ.get("KEYAVATAR_LEGACY_ROOT", "").strip()
    return value or None


def _first_existing(paths):
    fallback = None
    for path in paths:
        if not path:
            continue
        if fallback is None:
            fallback = path
        if os.path.exists(path):
            return path
    return fallback


MODEL_ROOT = os.environ.get("KEYAVATAR_MODEL_ROOT", os.path.join(PROJECT_ROOT, "models"))
_legacy_root = _legacy_project_root()
_vggface2_candidates = [
    os.path.join(MODEL_ROOT, "facenet_pytorch", "20180402-114759-vggface2.pt"),
    os.path.join(PROJECT_ROOT, "models", "facenet_pytorch", "20180402-114759-vggface2.pt"),
]
_arcface_candidates = [
    os.path.join(MODEL_ROOT, "insightface", "buffalo_l", "w600k_r50.onnx"),
    os.path.join(PROJECT_ROOT, "models", "insightface", "buffalo_l", "w600k_r50.onnx"),
]
if _legacy_root:
    _vggface2_candidates.append(
        os.path.join(_legacy_root, "models", "facenet_pytorch", "20180402-114759-vggface2.pt")
    )
    _arcface_candidates.append(os.path.join(_legacy_root, "models", "insightface", "buffalo_l", "w600k_r50.onnx"))

LOCAL_VGGFACE2_WEIGHT = _first_existing(_vggface2_candidates)
LOCAL_INSIGHTFACE_ARCFACE_ONNX = _first_existing(_arcface_candidates)


def load_local_vggface2_facenet(device):
    from facenet_pytorch import InceptionResnetV1

    model = InceptionResnetV1(pretrained=None, classify=False)
    model.logits = nn.Linear(512, 8631)
    state_dict = torch.load(LOCAL_VGGFACE2_WEIGHT, map_location="cpu")
    model.load_state_dict(state_dict)
    return model.to(device)


def resolve_local_arcface_onnx(user_path=""):
    candidates = []
    if user_path:
        candidates.append(os.path.expanduser(str(user_path)))
    candidates.extend(
        [
            LOCAL_INSIGHTFACE_ARCFACE_ONNX,
            os.path.join(os.getcwd(), "models", "insightface", "buffalo_l", "w600k_r50.onnx"),
            os.path.join(os.getcwd(), "weights", "w600k_r50.onnx"),
        ]
    )
    legacy_root = _legacy_project_root()
    if legacy_root:
        candidates.append(os.path.join(legacy_root, "models", "insightface", "buffalo_l", "w600k_r50.onnx"))
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def _onnx_attrs(node):
    import onnx

    attrs = {}
    for attr in node.attribute:
        attrs[attr.name] = onnx.helper.get_attribute_value(attr)
    return attrs


class TorchONNXArcFaceBackbone(nn.Module):
    """Execute the local InsightFace ArcFace ONNX graph with PyTorch ops.

    The weights stay frozen, but the forward pass is differentiable with
    respect to the input image.  The buffalo_l/w600k_r50 graph only uses a
    small op subset: Conv, BatchNormalization, PRelu, Add, Flatten, and Gemm.
    """

    SUPPORTED_OPS = {"Conv", "BatchNormalization", "PRelu", "Add", "Flatten", "Gemm"}

    def __init__(self, onnx_path):
        super().__init__()
        import onnx
        from onnx import numpy_helper

        model = onnx.load(onnx_path)
        unsupported = sorted({node.op_type for node in model.graph.node} - self.SUPPORTED_OPS)
        if unsupported:
            raise RuntimeError(f"Unsupported ArcFace ONNX ops: {unsupported}")

        self.input_name = model.graph.input[0].name
        self.output_name = model.graph.output[0].name
        self.nodes = []
        self._buffer_names = {}
        for idx, init in enumerate(model.graph.initializer):
            tensor = torch.from_numpy(numpy_helper.to_array(init).copy()).float()
            buf_name = f"onnx_init_{idx}"
            self.register_buffer(buf_name, tensor)
            self._buffer_names[init.name] = buf_name

        for node in model.graph.node:
            self.nodes.append(
                {
                    "op": node.op_type,
                    "inputs": list(node.input),
                    "outputs": list(node.output),
                    "attrs": _onnx_attrs(node),
                }
            )

    def _value(self, values, name):
        if name in values:
            return values[name]
        buf_name = self._buffer_names.get(name)
        if buf_name is None:
            raise KeyError(f"ONNX value not found: {name}")
        return getattr(self, buf_name)

    def _conv(self, values, inputs, attrs):
        x = self._value(values, inputs[0])
        weight = self._value(values, inputs[1])
        bias = self._value(values, inputs[2]) if len(inputs) > 2 and inputs[2] else None
        strides = tuple(attrs.get("strides", [1, 1]))
        dilations = tuple(attrs.get("dilations", [1, 1]))
        groups = int(attrs.get("group", 1))
        pads = list(attrs.get("pads", [0, 0, 0, 0]))
        if pads[0] == pads[2] and pads[1] == pads[3]:
            padding = (pads[0], pads[1])
        else:
            x = F.pad(x, (pads[1], pads[3], pads[0], pads[2]))
            padding = (0, 0)
        return F.conv2d(x, weight, bias, stride=strides, padding=padding, dilation=dilations, groups=groups)

    def _batch_norm(self, values, inputs, attrs):
        x = self._value(values, inputs[0])
        weight = self._value(values, inputs[1])
        bias = self._value(values, inputs[2])
        running_mean = self._value(values, inputs[3])
        running_var = self._value(values, inputs[4])
        eps = float(attrs.get("epsilon", 1e-5))
        return F.batch_norm(x, running_mean, running_var, weight=weight, bias=bias, training=False, eps=eps)

    def _gemm(self, values, inputs, attrs):
        a = self._value(values, inputs[0])
        b = self._value(values, inputs[1])
        c = self._value(values, inputs[2]) if len(inputs) > 2 and inputs[2] else 0.0
        alpha = float(attrs.get("alpha", 1.0))
        beta = float(attrs.get("beta", 1.0))
        if int(attrs.get("transA", 0)):
            a = a.transpose(-1, -2)
        if int(attrs.get("transB", 0)):
            b = b.transpose(-1, -2)
        return alpha * torch.matmul(a, b) + beta * c

    def forward(self, x):
        values = {self.input_name: x}
        for node in self.nodes:
            op = node["op"]
            inputs = node["inputs"]
            attrs = node["attrs"]
            if op == "Conv":
                out = self._conv(values, inputs, attrs)
            elif op == "BatchNormalization":
                out = self._batch_norm(values, inputs, attrs)
            elif op == "PRelu":
                out = F.prelu(self._value(values, inputs[0]), self._value(values, inputs[1]).reshape(-1))
            elif op == "Add":
                out = self._value(values, inputs[0]) + self._value(values, inputs[1])
            elif op == "Flatten":
                out = torch.flatten(self._value(values, inputs[0]), start_dim=int(attrs.get("axis", 1)))
            elif op == "Gemm":
                out = self._gemm(values, inputs, attrs)
            else:
                raise RuntimeError(f"Unsupported ArcFace ONNX op during forward: {op}")
            values[node["outputs"][0]] = out
        return values[self.output_name]


class ArcFaceWrapper(nn.Module):
    def __init__(self, device='cuda', backend="facenet_vggface2", arcface_onnx_path=""):
        super().__init__()
        self.device = device
        self.backend = str(backend or "facenet_vggface2").lower()
        self.arcface_onnx_path = arcface_onnx_path
        self.net = None
        self._init_model()

    def _init_model(self):
        """
        Initialize the frozen identity model.
        """
        try:
            if self.backend in {"arcface", "arcface_torch", "insightface_arcface", "arcface_insightface", "arcface_insightface_onnx_torch"}:
                onnx_path = resolve_local_arcface_onnx(self.arcface_onnx_path)
                if onnx_path is None:
                    raise FileNotFoundError(
                        "Cannot find InsightFace ArcFace ONNX. Set crypto.arcface_onnx_path "
                        "or place w600k_r50.onnx under models/insightface/buffalo_l/."
                    )
                self.net = TorchONNXArcFaceBackbone(onnx_path).to(self.device)
                self.net.eval()
                for p in self.net.parameters():
                    p.requires_grad_(False)
                print(f"[ArcFaceWrapper] Loaded differentiable InsightFace ArcFace ONNX via PyTorch: {onnx_path}")
                return


            from facenet_pytorch import InceptionResnetV1

            if os.path.exists(LOCAL_VGGFACE2_WEIGHT):
                self.net = load_local_vggface2_facenet(self.device)
                print(f"[ArcFaceWrapper] Loaded local VGGFace2 FaceNet weights: {LOCAL_VGGFACE2_WEIGHT}")
            else:

                self.net = InceptionResnetV1(pretrained='vggface2', classify=False).to(self.device)
                print("[ArcFaceWrapper] Local VGGFace2 weights not found; using facenet_pytorch default loader.")
            self.net.eval()

            for p in self.net.parameters():
                p.requires_grad_(False)
            print("[ArcFaceWrapper] Loaded Facenet-PyTorch InceptionResnetV1 model.")

        except Exception as e:
            print(f"[ArcFaceWrapper] Warning: Failed to load identity model backend={self.backend}: {e}")
            self.net = None

    def get_emb(self, aligned_face):
        """
        Extract embedding from aligned face images.
        Input is assumed to be in [0, 1] range.
        """
        if self.net is None:
            return None

        target_size = 112 if self.backend in {
            "arcface",
            "arcface_torch",
            "insightface_arcface",
            "arcface_insightface",
            "arcface_insightface_onnx_torch",
        } else 160
        if aligned_face.shape[-1] != target_size or aligned_face.shape[-2] != target_size:
            x = F.interpolate(aligned_face, size=(target_size, target_size), mode='bilinear', align_corners=False)
        else:
            x = aligned_face


        x = (x - 0.5) / 0.5


        if torch.is_grad_enabled() and x.requires_grad:
            emb = self.net(x)
        else:
            with torch.no_grad():
                emb = self.net(x)

        if self.backend in {
            "arcface",
            "arcface_torch",
            "insightface_arcface",
            "arcface_insightface",
            "arcface_insightface_onnx_torch",
        }:
            emb = F.normalize(emb, dim=-1)
        return emb

    def compute_sim(self, emb1, emb2):
        return F.cosine_similarity(emb1, emb2)

    def differentiable_align(self, images, landmarks_2d):
        """
        Align face images using 2D landmarks.
        Args:
            images: [B, 3, H, W]
            landmarks_2d: [B, 5, 2] - 5 keypoints (L-eye, R-eye, Nose, L-mouth, R-mouth)
        Returns:
            aligned_images: [B, 3, 112, 112]
        """
        B = images.shape[0]


        src = landmarks_2d
        dst = self.standard_landmarks.unsqueeze(0).expand(B, -1, -1)


        ones = torch.ones(B, 5, 1, device=self.device)
        X_dst = torch.cat([dst, ones], dim=2)
        X_src = src


        XT_X = torch.bmm(X_dst.transpose(1, 2), X_dst)
        XT_Y = torch.bmm(X_dst.transpose(1, 2), X_src)


        XT_X = XT_X + torch.eye(3, device=self.device).unsqueeze(0) * 1e-4

        inv_XT_X = torch.linalg.inv(XT_X)
        theta_T = torch.bmm(inv_XT_X, XT_Y)

        theta = theta_T.transpose(1, 2)


        H, W = images.shape[2], images.shape[3]


        N_src = torch.zeros(B, 3, 3, device=self.device)
        N_src[:, 0, 0] = 2.0 / W
        N_src[:, 1, 1] = 2.0 / H
        N_src[:, 0, 2] = -1.0
        N_src[:, 1, 2] = -1.0
        N_src[:, 2, 2] = 1.0


        N_dst_inv = torch.zeros(B, 3, 3, device=self.device)
        N_dst_inv[:, 0, 0] = 1.0 / (112 / 2.0)
        N_dst_inv[:, 1, 1] = 1.0 / (112 / 2.0)
        N_dst_inv[:, 0, 2] = -1.0
        N_dst_inv[:, 1, 2] = -1.0
        N_dst_inv[:, 2, 2] = 1.0


        theta_homo = torch.cat([theta, torch.tensor([0, 0, 1], device=self.device).view(1, 1, 3).expand(B, -1, -1)], dim=1)


        T_norm_src = N_src
        T_norm_dst = torch.zeros(B, 3, 3, device=self.device)
        T_norm_dst[:, 0, 0] = 2.0 / 112
        T_norm_dst[:, 1, 1] = 2.0 / 112
        T_norm_dst[:, 0, 2] = -1.0
        T_norm_dst[:, 1, 2] = -1.0
        T_norm_dst[:, 2, 2] = 1.0

        inv_T_norm_dst = torch.linalg.inv(T_norm_dst)

        M_final = torch.bmm(T_norm_src, torch.bmm(theta_homo, inv_T_norm_dst))


        theta_final = M_final[:, 0:2, :]

        grid = F.affine_grid(theta_final, torch.Size((B, 3, 112, 112)), align_corners=True)
        aligned_images = F.grid_sample(images, grid, align_corners=True)

        return aligned_images
