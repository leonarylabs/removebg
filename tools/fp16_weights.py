import onnx, numpy as np, sys
from onnx import numpy_helper, helper, TensorProto
src,dst=sys.argv[1],sys.argv[2]
m=onnx.load(src); g=m.graph
casts=[]; keep=[]; n_conv=0; saved=0
for t in g.initializer:
    if t.data_type==TensorProto.FLOAT and int(np.prod(t.dims))>=256:
        a=numpy_helper.to_array(t); h=a.astype(np.float16)
        if np.isinf(h).any(): keep.append(t); continue
        name16=t.name+'__fp16'
        keep.append(numpy_helper.from_array(h,name16))
        casts.append(helper.make_node('Cast',[name16],[t.name],to=TensorProto.FLOAT,name='cast_'+t.name))
        n_conv+=1; saved+=a.nbytes-h.nbytes
    else: keep.append(t)
del g.initializer[:]; g.initializer.extend(keep)
nodes=list(g.node); del g.node[:]; g.node.extend(casts+nodes)
onnx.save(m,dst); print('converted',n_conv,'initializers; saved %.0f MB'%(saved/1e6))
