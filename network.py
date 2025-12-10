import torch
import torch.nn as nn
import numpy as np

class UNetConvBlock(nn.Module):
    def __init__(self):
        super(UNetConvBlock, self).__init__()
        #3x3 block 
        #3x3 
                                            
        self.K1 = nn.Sequential(nn.ConstantPad2d(1, -0.1),
                                    nn.Conv2d(in_channels = 257, out_channels = 32, kernel_size = (3,3)),
                                    nn.BatchNorm2d(num_features = 32),
                                    nn.ReLU(inplace = True),                            
                                    nn.Conv2d(in_channels = 32, out_channels = 32, kernel_size = (3,3), padding = (1,1)),
                                    nn.BatchNorm2d(num_features = 32),
                                    nn.ReLU(inplace = True),                           
                                    nn.Conv2d(in_channels = 32, out_channels = 256, kernel_size = (3,3), padding = (1,1)),
                                    nn.BatchNorm2d(num_features = 256))
                                                        
        self.Q1 = nn.Sequential(nn.ConstantPad2d(1, -0.1),
                                    nn.Conv2d(in_channels = 257, out_channels = 32, kernel_size = (3,3)),
                                    nn.BatchNorm2d(num_features = 32),
                                    nn.ReLU(inplace = True),                            
                                    nn.Conv2d(in_channels = 32, out_channels = 32, kernel_size = (3,3), padding = (1,1)),
                                    nn.BatchNorm2d(num_features = 32),
                                    nn.ReLU(inplace = True),                           
                                    nn.Conv2d(in_channels = 32, out_channels = 256, kernel_size = (3,3), padding = (1,1)),
                                    nn.BatchNorm2d(num_features = 256))
                                                   
        self.V1 = nn.Sequential(nn.ConstantPad2d(1, -0.1),
                                    nn.Conv2d(in_channels = 257, out_channels = 32, kernel_size = (3,3)),
                                    nn.BatchNorm2d(num_features = 32),
                                    nn.ReLU(inplace = True),                            
                                    nn.Conv2d(in_channels = 32, out_channels = 32, kernel_size = (3,3), padding = (1,1)),
                                    nn.BatchNorm2d(num_features = 32),
                                    nn.ReLU(inplace = True),                           
                                    nn.Conv2d(in_channels = 32, out_channels = 256, kernel_size = (3,3), padding = (1,1)),
                                    nn.BatchNorm2d(num_features = 256))
                                                   
        self.softmax1 = nn.Softmax(dim = 2)
        self.softmax2 = nn.Softmax(dim = 3)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                
    def forward(self, input):        
        expTensorBatch = torch.tensor(torch.exp(torch.linspace(0, 1, steps = input.shape[2] * input.shape[3])).reshape(1, 1, input.shape[2], input.shape[3]), requires_grad=False).to(self.device)
        expTensorFull = expTensorBatch.expand(input.shape[0], -1, -1, -1)

        #Make shift attention
        K = self.K1(torch.cat([input, expTensorFull], dim = 1))
        Q = self.Q1(torch.cat([input, expTensorFull], dim = 1))
        V = self.V1(torch.cat([input, expTensorFull], dim = 1))
        
        #Make shift attention mechanism to choose between pixels
        output = self.softmax2(self.softmax1(Q * V / np.sqrt(V.shape[2])) / np.sqrt(V.shape[3])) * K
        
        return output
        
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        #Tensor for location of pixel relative to other pixels (relative x distance of each pixel)
        self.expTensorFull = torch.tensor(torch.exp(torch.linspace(0, 1, steps = 256 * 256)).reshape(1, 1, 256, 256), requires_grad=False).to(self.device)
        
        #Transpose of the location tensor for the context of where each pixel is (relative y distance of each pixel)
        self.expTensorTrans = torch.transpose(self.expTensorFull, 2, 3)
        
        #Initial dimension expansion
        self.linear1 = nn.Linear(3, 256)
        
        #Normalization and RELU
        self.batchnorm1 = nn.BatchNorm2d(num_features = 256)
        self.relu1 = nn.ReLU(inplace = True)
        
    def forward(self, input):
        x = torch.cat([input, self.expTensorFull.expand(input.shape[0], -1, -1, -1), self.expTensorTrans.expand(input.shape[0], -1, -1, -1)], 1)
        #Flip to allow for the linear layer 
        x = torch.transpose(x, 1, 3)
        x = self.linear1(x)
        
        #Flip back to image shape
        x = torch.transpose(x, 1, 3)
        
        #Normalize and activation
        x = self.batchnorm1(x)
        x = self.relu1(x)
        return x

#Change to a better upscaler after getting this one to work
class UNetColorizer(nn.Module):

    def __init__(self):
        super(UNetColorizer, self).__init__()
        
        #dimension expansion
        self.mlp1 = MLP()
        
        #Encoder
        self.encode1 = nn.Sequential(UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     nn.Conv2d(in_channels = 256, out_channels = 64, kernel_size = (3,3), padding = (1,1)), 
                                     nn.BatchNorm2d(num_features = 64))

                                             
        self.encode2 = nn.Sequential(nn.Conv2d(in_channels = 256, out_channels = 256, kernel_size = (3,3), padding = (1,1)), 
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     nn.Conv2d(in_channels = 256, out_channels = 64, kernel_size = (3,3), padding = (1,1)), 
                                     nn.BatchNorm2d(num_features = 64))
                                                                          
        self.encode3 = nn.Sequential(nn.Conv2d(in_channels = 256, out_channels = 256, kernel_size = (3,3), padding = (1,1)), 
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     nn.Conv2d(in_channels = 256, out_channels = 64, kernel_size = (3,3), padding = (1,1)), 
                                     nn.BatchNorm2d(num_features = 64))
                                     
        self.encode4 = nn.Sequential(nn.Conv2d(in_channels = 256, out_channels = 256, kernel_size = (3,3), padding = (1,1)), 
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256))
                                             
        #BottleNeck
        self.bottleNeck1 = nn.Sequential(nn.Conv2d(in_channels = 256, out_channels = 256, kernel_size = (3,3), padding = (1,1)), 
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256))
                                     
        self.bottleNeck2 = nn.Sequential(nn.Conv2d(in_channels = 256, out_channels = 256, kernel_size = (3,3), padding = (1,1)), 
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256))
        
        #Decoder
        self.decode1 = nn.Sequential(nn.Conv2d(in_channels = 512, out_channels = 256, kernel_size = (3,3), padding = (1,1)), 
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256))
                                     
        self.decode2 = nn.Sequential(nn.Conv2d(in_channels = 128, out_channels = 256, kernel_size = (3,3), padding = (1,1)), 
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256))                             
                                     
        self.decode3 = nn.Sequential(nn.Conv2d(in_channels = 128, out_channels = 256, kernel_size = (3,3), padding = (1,1)), 
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     UNetConvBlock(),
                                     nn.BatchNorm2d(num_features = 256))
                                     
        self.decode4 = nn.Sequential(nn.Conv2d(in_channels = 128, out_channels = 256, kernel_size = (3,3), padding = (1,1)), 
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True), 
                                     nn.Conv2d(in_channels = 256, out_channels = 256, kernel_size = (3,3), padding = (1,1)), 
                                     nn.BatchNorm2d(num_features = 256),
                                     nn.ReLU(inplace = True),
                                     nn.Conv2d(in_channels = 256, out_channels = 256, kernel_size = (3,3), padding = (1,1)), 
                                     nn.BatchNorm2d(num_features = 256))
                                                                          
        self.convolutionalizationLayers = nn.Sequential(nn.Conv2d(in_channels = 256, out_channels = 256, kernel_size = (1,1)),
                                                        nn.ReLU(inplace = True), 
                                                        nn.BatchNorm2d(num_features = 256),
                                                        nn.Conv2d(in_channels = 256, out_channels = 256, kernel_size = (1,1)),
                                                        nn.ReLU(inplace = True), 
                                                        nn.BatchNorm2d(num_features = 256),
                                                        nn.Conv2d(in_channels = 256, out_channels = 3, kernel_size = (1,1)))
                                                        
    def forward(self, input):
        #Hadamard product with a random tensor to expand the dimension (see fgl)
        x = self.mlp1(input)
        
        #Encoder
        encode1 = self.encode1(x)
        
        #256 x 256
        inputEncode2 = torch.zeros((encode1.shape[0], encode1.shape[1]*4, int(encode1.shape[2]/2), int(encode1.shape[3]/2)), device = encode1.device)
        inputEncode2[:, 0::4, :, :] = encode1[:, :, 0::2, 0::2]
        inputEncode2[:, 1::4, :, :] = encode1[:, :, 0::2, 1::2]
        inputEncode2[:, 2::4, :, :] = encode1[:, :, 1::2, 0::2]
        inputEncode2[:, 3::4, :, :] = encode1[:, :, 1::2, 1::2]
        
        encode2 = self.encode2(inputEncode2)
        
        #64 x 64
        inputEncode3 = torch.zeros((encode2.shape[0], encode2.shape[1]*4, int(encode2.shape[2]/2), int(encode2.shape[3]/2)), device = encode2.device)
        inputEncode3[:, 0::4, :, :] = encode2[:, :, 0::2, 0::2]
        inputEncode3[:, 1::4, :, :] = encode2[:, :, 0::2, 1::2]
        inputEncode3[:, 2::4, :, :] = encode2[:, :, 1::2, 0::2]
        inputEncode3[:, 3::4, :, :] = encode2[:, :, 1::2, 1::2]
               
        encode3 = self.encode3(inputEncode3)
        
        #32 x 32
        inputEncode4 = torch.zeros((encode3.shape[0], encode3.shape[1]*4, int(encode3.shape[2]/2), int(encode3.shape[3]/2)), device = encode3.device)
        inputEncode4[:, 0::4, :, :] = encode3[:, :, 0::2, 0::2]
        inputEncode4[:, 1::4, :, :] = encode3[:, :, 0::2, 1::2]
        inputEncode4[:, 2::4, :, :] = encode3[:, :, 1::2, 0::2]
        inputEncode4[:, 3::4, :, :] = encode3[:, :, 1::2, 1::2]
               
        encode4 = self.encode4(inputEncode4)
        
        #Bottle Neck
        bottleNeck1 = self.bottleNeck1(encode4)
        bottleNeck2 = self.bottleNeck2(bottleNeck1)

        #Decoder        
        #32 x 32
        decode1 = self.decode1(torch.concatenate((bottleNeck2, encode4), 1))

        #64 x 64
        inputDecode2 = torch.zeros((decode1.shape[0], int(decode1.shape[1]/4), int(decode1.shape[2]*2), int(decode1.shape[3]*2)), device = decode1.device)
        inputDecode2[:, :, 0::2, 0::2] = decode1[:, 0::4, :, :]
        inputDecode2[:, :, 0::2, 1::2] = decode1[:, 1::4, :, :]
        inputDecode2[:, :, 1::2, 0::2] = decode1[:, 2::4, :, :]
        inputDecode2[:, :, 1::2, 1::2] = decode1[:, 3::4, :, :]
        
        decode2 = self.decode2(torch.concatenate((inputDecode2, encode3), 1))
        
        #128 x 128
        inputDecode3 = torch.zeros((decode2.shape[0], int(decode2.shape[1]/4), int(decode2.shape[2]*2), int(decode2.shape[3]*2)), device = decode2.device)
        inputDecode3[:, :, 0::2, 0::2] = decode2[:, 0::4, :, :]
        inputDecode3[:, :, 0::2, 1::2] = decode2[:, 1::4, :, :]
        inputDecode3[:, :, 1::2, 0::2] = decode2[:, 2::4, :, :]
        inputDecode3[:, :, 1::2, 1::2] = decode2[:, 3::4, :, :]
        
        decode3 = self.decode3(torch.concatenate((inputDecode3, encode2), 1))
        
        #256 x 256
        inputDecode4 = torch.zeros((decode3.shape[0], int(decode3.shape[1]/4), int(decode3.shape[2]*2), int(decode3.shape[3]*2)), device = decode3.device)
        inputDecode4[:, :, 0::2, 0::2] = decode3[:, 0::4, :, :]
        inputDecode4[:, :, 0::2, 1::2] = decode3[:, 1::4, :, :]
        inputDecode4[:, :, 1::2, 0::2] = decode3[:, 2::4, :, :]
        inputDecode4[:, :, 1::2, 1::2] = decode3[:, 3::4, :, :]
        
        decode4 = self.decode3(torch.concatenate((inputDecode4, encode1), 1))
        output = self.convolutionalizationLayers(decode4)
        
        return output
