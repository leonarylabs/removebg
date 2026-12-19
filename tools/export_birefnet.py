import sys, time, torch, numpy as np
sys.path.insert(0,'BiRefNet')
from PIL import Image
from models.birefnet import BiRefNet
size=int(sys.argv[1])
m=BiRefNet(bb_pretrained=False)
sd=torch.load('work/birefnet_lite.pth',map_location='cpu')
sd={k.replace('module.','').replace('_orig_mod.','').replace('squeeze_0.','squeeze_module.0.'):v for k,v in sd.items()}
r=m.load_state_dict(sd,strict=False); print('missing',len(r.missing_keys),r.missing_keys[:5],'unexpected',len(r.unexpected_keys),r.unexpected_keys[:5])
m.eval()
mean=np.array([0.485,0.456,0.406],np.float32); std=np.array([0.229,0.224,0.225],np.float32)
def prep(path):
    im=Image.open(path).convert('RGB'); x=np.asarray(im.resize((size,size),Image.BILINEAR),np.float32)/255
    return im, torch.from_numpy(((x-mean)/std).transpose(2,0,1)[None].astype(np.float32))
im,x=prep('work/animal-1.jpg')
with torch.no_grad():
    t=time.time(); y=m(x)[-1].sigmoid()[0,0].numpy(); print('torch fwd %.1fs'%(time.time()-t), y.shape, y.min(), y.max())
np.save(f'work/torch_ref_{size}.npy',y)

# ---- ONNX export ----
import torch.nn.functional as F
import models.modules.deform_conv as dc
def dcn_forward(self, x):
    offset=self.offset_conv(x); mask=2.*torch.sigmoid(self.modulator_conv(x))
    w=self.regular_conv.weight; O,C,kh,kw=w.shape; pad=self.padding if isinstance(self.padding,int) else self.padding[0]
    B,_,H,W=x.shape
    ys=torch.arange(H,dtype=x.dtype)[:,None].expand(H,W); xs=torch.arange(W,dtype=x.dtype)[None,:].expand(H,W)
    cols=[]
    for i in range(kh):
        for j in range(kw):
            k=i*kw+j
            py=ys+(i-pad)+offset[:,2*k]; px=xs+(j-pad)+offset[:,2*k+1]
            grid=torch.stack([2*px/(W-1)-1, 2*py/(H-1)-1],-1)
            cols.append(F.grid_sample(x,grid,mode='bilinear',padding_mode='zeros',align_corners=True)*mask[:,k:k+1])
    cols=torch.stack(cols,2).reshape(B,C*kh*kw,H,W)
    out=F.conv2d(cols,w.reshape(O,C*kh*kw,1,1))
    if self.regular_conv.bias is not None: out=out+self.regular_conv.bias.view(1,-1,1,1)
    return out
dc.DeformableConv2d.forward=dcn_forward
with torch.no_grad():
    y2=m(x)[-1].sigmoid()[0,0].numpy()
print('patched vs original: max abs diff %.2e, mean %.2e'%(np.abs(y2-y).max(), np.abs(y2-y).mean()))
class Wrap(torch.nn.Module):
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,x): return s.m(x)[-1]
w=Wrap(m).eval()
out=f'work/birefnet_lite_{size}_raw.onnx'
with torch.no_grad():
    torch.onnx.export(w,(x,),out,input_names=['input_image'],output_names=['output_image'],opset_version=17,dynamo=False,do_constant_folding=True)
print('exported',out)
