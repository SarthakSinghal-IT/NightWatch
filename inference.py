import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import json, argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras as K
from keras import layers as L

def build(flip):
    inp=K.Input((32,32,3)); z=L.Rescaling(1/127.5,offset=-1)(inp)
    if flip: z=L.RandomFlip('horizontal',seed=27)(z)
    for c in (32,64,96):
        for _ in range(2):
            z=L.Conv2D(c,3,padding='same',use_bias=False,kernel_initializer=K.initializers.HeNormal(seed=27+c+_))(z)
            z=L.Activation('relu')(L.BatchNormalization()(z))
        z=L.MaxPooling2D()(z)
    z=L.GlobalAveragePooling2D()(z)
    model=K.Model(inp,L.Dense(8,activation='softmax',kernel_initializer=K.initializers.GlorotUniform(seed=27))(z))
    return model

ROOT = Path(__file__).resolve().parent
cfg = json.loads((ROOT/'config.json').read_text())
model = build(cfg['flip'])
model.load_weights(ROOT/'camera.weights.h5')

def predict(path):
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert('RGB').resize((32,32), Image.Resampling.BILINEAR)
        p = model(np.asarray(rgb)[None], training=False).numpy()[0]
    confidence = float(p.max())
    record = confidence < cfg['threshold']
    return dict(label='unfamiliar' if record else cfg['classes'][int(p.argmax())],
                confidence=confidence, decision='record' if record else 'skip', alert=record)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('image')
    print(json.dumps(predict(parser.parse_args().image), indent=2))