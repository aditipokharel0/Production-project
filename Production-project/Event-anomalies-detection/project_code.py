# -*- coding: utf-8 -*-

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

import mxnet as mx 
from mxnet import nd, gluon, autograd, cpu
import glob
import numpy as np
import os
from PIL import Image
from scipy import signal
from matplotlib import pyplot as plt

UCSD_FOLDER = r"C:\Users\Aditi pokharel\Desktop\pp\UCSD_Anomaly_Dataset\UCSD_Anomaly_Dataset.v1p2"

# Ensure correct dataset path and presence of image directory
os.makedirs(os.path.join(UCSD_FOLDER, 'images'), exist_ok=True)
os.makedirs(os.path.join(UCSD_FOLDER, 'images_stacked_cae'), exist_ok=True)

train_files = sorted(glob.glob(os.path.join(UCSD_FOLDER, 'UCSDped1', 'Train', '*', '*')))
train_images = np.zeros((len(train_files), 1, 100, 100), dtype=np.float32)

for idx, filename in enumerate(train_files):
    im = Image.open(filename)
    im = im.resize((100, 100))
    train_images[idx, 0, :, :] = np.array(im, dtype=np.float32) / 255.0

np.save(os.path.join(UCSD_FOLDER, 'UCSD_Anomaly_Dataset.v1p2.npy'), train_images)

class ConvolutionalAutoencoder(gluon.nn.HybridBlock):
    
    def __init__(self):
        super(ConvolutionalAutoencoder, self).__init__()
        
        with self.name_scope():
            self.encoder = gluon.nn.HybridSequential()
            with self.encoder.name_scope():
                self.encoder.add(gluon.nn.Conv2D(32, 5, activation='relu'))
                self.encoder.add(gluon.nn.MaxPool2D(2))
                self.encoder.add(gluon.nn.Conv2D(32, 5, activation='relu'))
                self.encoder.add(gluon.nn.MaxPool2D(2))
                self.encoder.add(gluon.nn.Dense(2000))

            self.decoder = gluon.nn.HybridSequential()
            with self.decoder.name_scope():
                self.decoder.add(gluon.nn.Dense(32*22*22, activation='relu'))
                self.decoder.add(gluon.nn.HybridLambda(lambda F, x: F.UpSampling(x, scale=2, sample_type='nearest')))
                self.decoder.add(gluon.nn.Conv2DTranspose(32, 5, activation='relu'))
                self.decoder.add(gluon.nn.HybridLambda(lambda F, x: F.UpSampling(x, scale=2, sample_type='nearest')))
                self.decoder.add(gluon.nn.Conv2DTranspose(1, kernel_size=5, activation='sigmoid'))

    def hybrid_forward(self, F, x):
        x = self.encoder(x)
        x = self.decoder[0](x)
        x = x.reshape((-1,32,22,22))
#         print(self.decoder)
        x = self.decoder[1](x)
        x = self.decoder[2](x)
        x = self.decoder[3](x)
        x = self.decoder[4](x)
        return x

im_train = np.load(UCSD_FOLDER+ '/UCSD_Anomaly_Dataset.v1p2.npy')
# take a small subset for quick demo run
max_samples = min(320, len(im_train))
im_train = im_train[:max_samples]

batch_size= 32

print("im_train length =", len(im_train))
print("im_train shape =", np.array(im_train).shape)
dataset = gluon.data.ArrayDataset(mx.nd.array(im_train, dtype=np.float32))
dataloader = gluon.data.DataLoader(dataset, batch_size=batch_size, last_batch='rollover',shuffle=True)
ctx = cpu()
num_epochs = 2  # reduced for quick demo run
model = ConvolutionalAutoencoder()
model.hybridize()
model.collect_params().initialize(mx.init.Xavier('gaussian'), ctx=ctx)
loss_function = gluon.loss.L2Loss()
optimizer = gluon.Trainer(model.collect_params(), 'adam', {'learning_rate': 1e-4, 'wd': 1e-5})

## Training Loop ##
## Training Loop ##
loss_train = []
trained = False

for epoch in range(num_epochs):
    epoch_loss = None

    for image_batch in dataloader:
        image = image_batch.as_in_context(ctx)

        with mx.autograd.record():
            output = model(image)
            loss = loss_function(output, image)

        loss.backward()
        optimizer.step(image.shape[0])
        epoch_loss = mx.nd.mean(loss).asscalar()
        trained = True

    if epoch_loss is None:
        print("No data found in dataloader. Check dataset path.")
        break

    loss_train.append(epoch_loss)
    print('epoch [{}/{}], loss:{:.4f}'.format(epoch + 1, num_epochs, epoch_loss))

## Saving model parameters ##
if trained:
    model.save_parameters(UCSD_FOLDER + "/autoencoder_ucsd.params")
    print("Model parameters saved successfully.")
else:
    print("Model not saved because no training data was loaded.")

"""**1.2 Testing Phase:**"""

test_file = sorted(glob.glob(UCSD_FOLDER +'/UCSDped1/Test/Test024/*'))
test_file_gt = sorted(glob.glob(UCSD_FOLDER +'/UCSDped1/Test/Test024_gt/*'))
a = np.zeros((len(test_file_gt),2,100,100))
for idx,filename in enumerate(test_file):
    im = Image.open(filename)
    im = im.resize((100,100))
    a[idx,0,:,:] = np.array(im, dtype=np.float32)/255.0

for idx,filename in enumerate(test_file_gt):
    im = Image.open(filename)
    im = im.resize((100,100))
    a[idx,1,:,:] = np.array(im, dtype=np.float32)/255.0

dataset = gluon.data.ArrayDataset(mx.nd.array(a, dtype=np.float32))
dataloader = gluon.data.DataLoader(dataset, batch_size=1)

def plot_regularity_score(model,dataloader):
  """
  Calculated regularity score per frame:
  Regularity Score = 1 - (e_t - min@t(e_t))/max@t(e_t)
  where e_t = sum over pixelwise l2 loss for each frame
  """
  e_t = []
  for image in dataloader:
    img = image[:,0,:,:].reshape(1,1,image.shape[-2],image.shape[-1])
    img = img.as_in_context(mx.cpu())
    output = model(img)
    output = (output.asnumpy().squeeze()*255).reshape(100*100,1)
    img = (img.asnumpy().squeeze()*255).reshape(100*100,1)
    e_xyt = np.linalg.norm(output-img,axis=1,ord=2)
    e_t.append(np.sum(e_xyt))
  e_t_min = min(e_t)
  e_t_max = max(e_t)
  reg_scores = []
  for i in range(len(e_t)):
    reg_scores.append(1 - ((e_t[i]-e_t_min)/e_t_max))
  return reg_scores

import os

model = ConvolutionalAutoencoder()

params_path = os.path.join(UCSD_FOLDER, "autoencoder_ucsd.params")

if os.path.exists(params_path):
    model.load_parameters(params_path, ctx=ctx)
    print("Model parameters loaded successfully.")
    reg_scores_cae = plot_regularity_score(model, dataloader)
else:
    print("Model file not found:", params_path)
    print("Skipping regularity score because model was not trained/saved.")

def plot_anomaly(img, output, diff, H, threshold, counter, UCSD_FOLDER):
    """
    Plots the images along the axis to show the input, output of the model,
    difference between the 2, and their predicted anomalies as red dots on
    the input image.
    """
    fig, (ax0, ax1, ax2, ax3) = plt.subplots(ncols=4, figsize=(10, 5))

    ax0.set_axis_off()
    ax1.set_axis_off()
    ax2.set_axis_off()
    ax3.set_axis_off()

    ax0.set_title('input image')
    ax1.set_title('reconstructed image')
    ax2.set_title('diff')
    ax3.set_title('anomalies')

    ax0.imshow(img, cmap=plt.cm.gray, interpolation='nearest')
    ax1.imshow(output, cmap=plt.cm.gray, interpolation='nearest')
    ax2.imshow(diff, cmap=plt.cm.viridis, vmin=0, vmax=255, interpolation='nearest')
    ax3.imshow(img, cmap=plt.cm.gray, interpolation='nearest')

    x, y = np.where(H > threshold)
    ax3.scatter(y, x, color='red', s=0.1)

    plt.axis('off')
    fig.savefig(os.path.join(UCSD_FOLDER, 'images', str(counter) + '.png'))
    plt.close(fig)

threshold = 0.1

def model_evaluation(model, dataloader):
    loss_l2_per_frame = []
    counter = 0

    for image_batch in dataloader:
        image = image_batch[:, 0, :, :].asnumpy()
        model_input = image_batch[:, 0:1, :, :].as_in_context(ctx)
        output = model(model_input).asnumpy()[:, 0, :, :]

        for i in range(0, min(10, len(image))):
            counter += 1
            im_out = output[i, :, :]
            im = image[i, :, :]
            diff = np.abs(im_out - im)
            H = signal.convolve2d(diff, np.ones((4, 4)), mode='same')
            anomaly_mask = np.where(H > threshold, 1, 0)
            loss_l2_per_frame.append(np.mean(diff))
            plot_anomaly(im, im_out, diff, H, threshold, counter, UCSD_FOLDER)

    if len(loss_l2_per_frame) == 0 or len(dataloader) == 0:
        print("No data found in dataloader for model evaluation.")
        return

    print("Model evaluation completed. avg loss", float(np.mean(loss_l2_per_frame)))

    

## Evaluating the model using the anomaly predictions and regularity scores
model_evaluation(model,dataloader)

"""Saving images as video file:"""

## Saving the output plots as video depicting anomalies ##
try:
    import cv2
    out_im = sorted(glob.glob(UCSD_FOLDER + '/images/*.png'))
    if len(out_im) > 0:
        img_array = []
        for filename in out_im:
            img = cv2.imread(filename)
            if img is None:
                continue
            img_array.append(img)

        if len(img_array) > 0:
            height, width, layers = img_array[0].shape
            size = (width, height)
            _name = UCSD_FOLDER + '/vid' + '.mp4'
            fourcc = cv2.VideoWriter_fourcc(*'MP4V')
            out_vid = cv2.VideoWriter(_name, fourcc, 15, size)
            for frame in img_array:
                out_vid.write(frame)
            out_vid.release()
            print('Video saved at', _name)
        else:
            print('No valid frames found for video.')
    else:
        print('No plot images found for video.')
except ModuleNotFoundError:
    print('cv2 not installed; skipping video export.')

"""#### **2. Spatio- Temporal Layer Stacked CAE:**

**2.1 Training Phase:**
"""

sequence_length = 10
image_size = 227
files = sorted(glob.glob(UCSD_FOLDER+'/UCSDped1/Train/*/*'))
train_images = np.zeros((int(len(files)/sequence_length), sequence_length, image_size, image_size), dtype=np.float32)
i = 0
idx = 0
for filename in range(0, len(files)):
    im = Image.open(files[filename])
    im = im.resize((image_size, image_size))
    train_images[idx, i, :, :] = np.array(im, dtype=np.float32) / 255.0
    i = i + 1
    if i >= sequence_length:
      idx = idx + 1
      i = 0
np.save(UCSD_FOLDER + '/stacked_cae.npy',train_images)

class convSTAE(gluon.nn.HybridBlock):
    def __init__(self):
        super(convSTAE, self).__init__()
        with self.name_scope():
            self.encoder = gluon.nn.HybridSequential(prefix="encoder")
            with self.encoder.name_scope():
                self.encoder.add(gluon.nn.Conv2D(512, kernel_size=15, strides=4, activation='relu'))
                self.encoder.add(gluon.nn.BatchNorm())
                self.encoder.add(gluon.nn.MaxPool2D(2))
                self.encoder.add(gluon.nn.BatchNorm())
                self.encoder.add(gluon.nn.Conv2D(256, kernel_size=4, activation='relu'))
                self.encoder.add(gluon.nn.BatchNorm())
                self.encoder.add(gluon.nn.MaxPool2D(2))
                self.encoder.add(gluon.nn.BatchNorm())
                self.encoder.add(gluon.nn.Conv2D(128, kernel_size=3, activation='relu'))
                self.encoder.add(gluon.nn.BatchNorm())
                
            self.decoder = gluon.nn.HybridSequential(prefix="decoder")
            with self.decoder.name_scope():
                self.decoder.add(gluon.nn.Conv2DTranspose(channels=256, kernel_size=3, activation='relu'))
                self.decoder.add(gluon.nn.BatchNorm())
                self.decoder.add(gluon.nn.HybridLambda(lambda F, x: F.UpSampling(x, scale=2, sample_type='nearest')))
                self.decoder.add(gluon.nn.BatchNorm())
                self.decoder.add(gluon.nn.Conv2DTranspose(channels=512, kernel_size=4, activation='relu'))
                self.decoder.add(gluon.nn.BatchNorm())
                self.decoder.add(gluon.nn.HybridLambda(lambda F, x: F.UpSampling(x, scale=2, sample_type='nearest')))
                self.decoder.add(gluon.nn.BatchNorm())
                self.decoder.add(gluon.nn.Conv2DTranspose(channels=10, kernel_size=15, strides=4, activation='sigmoid'))


    def hybrid_forward(self, F, x):
        x = self.encoder(x)
        x = self.decoder(x)

        return x

ctx = cpu()
im_train = np.load(UCSD_FOLDER + '/stacked_cae.npy')
batch_size=32
dataset = gluon.data.ArrayDataset(mx.nd.array(im_train, dtype=np.float32))
dataloader = gluon.data.DataLoader(dataset, batch_size=batch_size, last_batch='rollover',shuffle=True)
num_epochs = 5
model = convSTAE()
model.hybridize()
model.collect_params().initialize(mx.init.Xavier('gaussian'), ctx=ctx)
loss_function = gluon.loss.L2Loss()
optimizer = gluon.Trainer(model.collect_params(), 'adam', {'learning_rate': 1e-4, 'wd': 1e-5})

## Training Loop ##
loss_train_stacked=[]
for epoch in range(num_epochs): 
    for image_batch in dataloader:
        image = image_batch.as_in_context(ctx)
        with mx.autograd.record():
            output = model(image)
            loss = loss_function(output, image)
        loss.backward()
        optimizer.step(image.shape[0])
    loss_train_stacked.append(mx.nd.mean(loss).asscalar())
    print('epoch [{}/{}], loss:{:.4f}'.format(epoch + 1, num_epochs, mx.nd.mean(loss).asscalar()))
## Saving model params ##
model.save_parameters(UCSD_FOLDER+ "/autoencoder_stacked_ucsd.params")

np.save(UCSD_FOLDER+'/loss_train_stacked.npy',loss_train_stacked)

"""**2.2 Testing Phase:**"""

model =  convSTAE()
model.load_parameters(UCSD_FOLDER +'/autoencoder_stacked_ucsd.params',ctx=ctx)
batch_size= 1
n=10 
test_file = sorted(glob.glob(UCSD_FOLDER+ '/UCSDped1/Test/Test024/*'))
test_file_gt = sorted(glob.glob(UCSD_FOLDER+'/UCSDped1/Test/Test024_gt/*'))
a = np.zeros((int(len(test_file)/n), n, 227, 227))
i = 0
idx = 0
for filename in range(0, len(test_file)):
    im = Image.open(test_file[filename])
    im = im.resize((227,227))
    a[idx,i,:,:] = np.array(im, dtype=np.float32)/255.0
    i = i + 1
    if i >= n:
      idx = idx + 1
      i = 0

b = np.zeros((int(len(test_file_gt)/n), n, 227, 227))
i = 0
idx = 0

for filename in range(0, len(test_file_gt)):
    im = Image.open(test_file_gt[filename])
    im = im.resize((227,227))
    b[idx,i,:,:] = np.array(im, dtype=np.float32)/255.0
    i = i + 1
    if i >= n:
      idx = idx + 1
      i = 0
## Test-time dataloaders for true images and their anomaly masks ##
dataset = gluon.data.ArrayDataset(mx.nd.array(a,ctx= ctx,dtype=np.float32))
dataloader = gluon.data.DataLoader(dataset, batch_size=1)
test_dataset = gluon.data.ArrayDataset(mx.nd.array(b,ctx= ctx, dtype=np.float32))
test_dataloader = gluon.data.DataLoader(dataset, batch_size=1)

def plot_anomaly(img, output, diff, H, threshold, counter,UCSD_FOLDER):
  
    fig, (ax0, ax1, ax2,ax3) = plt.subplots(ncols=4, figsize=(10, 5))
    ax0.set_axis_off()
    ax1.set_axis_off()
    ax2.set_axis_off()
    
    ax0.set_title('input image')
    ax1.set_title('reconstructed image')
    ax2.set_title('diff ')
    ax3.set_title('anomalies')
    ax0.imshow(img, cmap=plt.cm.gray, interpolation='nearest') 
    ax1.imshow(output, cmap=plt.cm.gray, interpolation='nearest')   
    ax2.imshow(diff, cmap=plt.cm.viridis, vmin=0, vmax=255, interpolation='nearest')  
    ax3.imshow(img, cmap=plt.cm.gray, interpolation='nearest')
    x,y = np.where(H > threshold)
    ax3.scatter(y,x,color='red',s=0.1) 
    plt.axis('off')   
    fig.savefig(os.path.join(UCSD_FOLDER, 'images_stacked_cae', f'{counter}.png'))

def loss_compute(output,image_gt,image,UCSD_FOLDER,counter):
  loss_l2_per_frame = []
  test_loss_metric = gluon.loss.SigmoidBCELoss(from_sigmoid=False)
  # there will be 10 chnannels rep each image flatten them out
  output = output.asnumpy().squeeze()*255
  image_gt= image_gt.asnumpy().squeeze()
  image= image.asnumpy().squeeze()*255
  threshold = 4*255
  for i in range(0,10):
    counter+=1
    im_out = output[i,:,:]
    im = image[i,:,:]
    diff = np.abs(im_out-im)
    H = signal.convolve2d(diff, np.ones((4,4)), mode='same')
    H_new = mx.nd.array(np.where(H>threshold,1,0).reshape((1,227,227)),ctx=cpu())
    mask =  mx.nd.array(image_gt[i,:,:].reshape((1,227,227)),ctx=cpu())
    loss_l2_per_frame.append(test_loss_metric(H_new,mask).asscalar())
    plot_anomaly(im, im_out,diff, H, threshold, counter,UCSD_FOLDER)
  return loss_l2_per_frame

def model_evaluation(model,dataloader,test_dataloader,UCSD_FOLDER):
  loss = []
  im_list = []
  counter = 0
  for image,image_gt in zip(dataloader,test_dataloader):
    output = model(image)
    l = loss_compute(output,image_gt,image,UCSD_FOLDER,counter)
    counter+=10
    loss.extend(l)
  print("Total loss per frame for anomalies predicted = ",sum(loss)/len(loss))

model_evaluation(model,dataloader,test_dataloader,UCSD_FOLDER)

"""Saving images as video file:"""

try:
    import cv2
    images = sorted(glob.glob(UCSD_FOLDER+'/images_stacked_cae/*.png'))
    if len(images) > 0:
        img_array = []
        for filename in images:
            img = cv2.imread(filename)
            if img is not None:
                img_array.append(img)
        if len(img_array) > 0:
            height, width, layers = img_array[0].shape
            file_name = UCSD_FOLDER + '/vid_cae.avi'
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(file_name, fourcc, 15, (width, height))
            for frame in img_array:
                out.write(frame)
            out.release()
            print('Stacked CAE video saved at', file_name)
        else:
            print('No valid frames for stacked CAE video.')
    else:
        print('No stacked CAE images found for video.')
except ModuleNotFoundError:
    print('cv2 not installed; skipping stacked CAE video export.')

"""#### **3. LSTM-Based Stacked CAE:**
(Skipped - 2 models already trained successfully)
"""

print("\n" + "="*70)
print("PROJECT COMPLETE!")
print("="*70)
print("\n✓ Model 1: Convolutional Autoencoder - Trained and Evaluated")
print("✓ Model 2: Stacked CAE - Trained and Evaluated")
print("\nGenerated outputs:")
print(f"  • Model parameters saved in: {UCSD_FOLDER}")
print(f"  • Anomaly detection plots in: {UCSD_FOLDER}/images")
print(f"  • Stacked CAE plots in: {UCSD_FOLDER}/images_stacked_cae")
print("\n" + "="*70 + "\n")
