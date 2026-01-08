import os
import random
import numpy as np

import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data
import torchvision.datasets as dset
import torchvision.transforms as transforms
import torchvision.utils as vutils
from torch.autograd import Variable
import torch.nn.functional as F



def SSD_loss(pred_confidence, pred_box, ann_confidence, ann_box):
    #input:
    #pred_confidence -- the predicted class labels from SSD, [batch_size, num_of_boxes, num_of_classes]
    #pred_box        -- the predicted bounding boxes from SSD, [batch_size, num_of_boxes, 4] # 4 = 4 coordinates per box
    #ann_confidence  -- the ground truth class labels, [batch_size, num_of_boxes, num_of_classes]
    #ann_box         -- the ground truth bounding boxes, [batch_size, num_of_boxes, 4]
    #
    #output:
    #loss -- a single number for the value of the loss function, [1]

    #TODO: write a loss function for SSD
    #
    #For confidence (class labels), use cross entropy (F.cross_entropy)
    #You can try F.binary_cross_entropy and see which loss is better
    #For box (bounding boxes), use smooth L1 (F.smooth_l1_loss)
    #
    #Note that you need to consider cells carrying objects and empty cells separately.
    #I suggest you to reshape confidence to [batch_size*num_of_boxes, num_of_classes]
    #and reshape box to [batch_size*num_of_boxes, 4].
    #Then you need to figure out how you can get the indices of all cells carrying objects,
    #and use confidence[indices], box[indices] to select those cells.

    lambda_noobj = 0.5

    # ---------------- Reshape ----------------- #

    # get the batch size, num boxes, num class from  [batch_size, num_of_boxes, num_of_classes]
    batch_size = pred_confidence.shape[0]
    num_boxes = pred_confidence.shape[1]
    num_class = pred_confidence.shape[2]

    # reshape confidence to [batch_size*num_of_boxes, num_of_classes]
    # .flatten all but last dimensions of num_classes -> calc first dimension automatically batch_size*num_of_boxes
    pred_confidence = pred_confidence.reshape(-1, num_class)
    ann_confidence = ann_confidence.reshape(-1, num_class)
    print("pred_confidence.shape", pred_confidence.shape)
    print("ann_confidence.shape", ann_confidence.shape)

    # flatten all but last dimension of size 4 (coords (tx, ty, tw, th)) -> calc first dimension  batch_size*num_of_boxes
    pred_box = pred_box.reshape(-1, 4)
    ann_box = ann_box.reshape(-1, 4)
    print("pred_box.shape", pred_box.shape)
    print("ann_box.shape", ann_box.shape)

    # ---------------- Cells carrying objects ----------------- #
    # get the indices of all cells carrying objects
    # num_of_classes, in this assignment, 4: cat, dog, person, background

    # [batch_size*num_of_boxes, num_of_classes].shape[1] = num_class -> -1 gives the index of last class
    background_class_index = ann_confidence.shape[1] - 1

    # finding boxes that are not background (has objects)
    # for each row, we find a class with highest confidence score -> [0.1, 0.2, 0.05, 0.65], argmax returns 3
    object_class_index = torch.argmax(ann_confidence, dim=1) != background_class_index

    # convert one-hot targets -> class indices for CE
    ann_labels = torch.argmax(ann_confidence, dim=1)

    print("object_class_index", object_class_index)

    # ---------------- Confidence Loss ----------------- #
    # Objects
    # For confidence (class labels), use cross entropy (F.cross_entropy)
    # You can try F.binary_cross_entropy and see which loss is better
    # object_class_loss = F.cross_entropy(pred_confidence[object_class_index], ann_labels[object_class_index])
    object_class_loss_binary = F.binary_cross_entropy(pred_confidence[object_class_index], ann_confidence[object_class_index])

    # using cross entropy
    # object_class_loss = F.cross_entropy(pred_confidence[object_class_index], ann_labels[object_class_index])

    #  Background
    # background_class_loss = F.cross_entropy(pred_confidence[~object_class_index], ann_labels[~object_class_index])
    background_class_loss_binary = F.binary_cross_entropy(pred_confidence[(~object_class_index)], ann_confidence[(~object_class_index)])

    # total confidence loss

    # loss_confidence = object_class_loss + lambda_noobj*background_class_loss
    loss_confidence_binary = object_class_loss_binary + lambda_noobj*background_class_loss_binary

    # print("loss_confidence", loss_confidence)
    print("loss_confidence_binary", loss_confidence_binary)

    # ---------------- Bounding box loss ----------------- #
    # For box (bounding boxes), use smooth L1 (F.smooth_l1_loss)
    bb_box_loss = F.smooth_l1_loss(pred_box[object_class_index], ann_box[object_class_index], reduction='mean')
    print("bb_box_loss", bb_box_loss)

    # ---------------- Calculate total loss ----------------- #
    # total_loss = loss_confidence + bb_box_loss
    total_loss_binary = loss_confidence_binary + bb_box_loss

    # print("total_loss", total_loss)
    print("total_loss", total_loss_binary)

    return total_loss_binary

class SSD(nn.Module):

    def __init__(self, class_num):
        super(SSD, self).__init__()

        self.class_num = class_num #num_of_classes, in this assignment, 4: cat, dog, person, background

        #TODO: define layers
        # Objective 1: We have to go from 320x320 to 10x10

        # first, storing number of classes
        self.class_num = class_num

        # ------------------ Architecture ------------------ #
        # ------------------ Part 1  ------------------ #
        # [N, 3, 320, 320] -> conv(3,64,3,2), bn, relu -> [N, 64, 160, 160]
        self.conv_320_160_1 = self.conv_bn_relu(3, 64, 3, 2, 1)
        # [N, 3, 160, 160] -> conv(64,64,3,1), bn, relu -> [N, 64, 160, 160]
        self.conv_160_160_1 = self.conv_bn_relu(64, 64, 3, 1, 1)
        # [N, 3, 160, 160] -> conv(64,64,3,1), bn, relu -> [N, 64, 160, 160]
        self.conv_160_160_2 = self.conv_bn_relu(64, 64, 3, 1, 1)

        # [N, 3, 160, 160] -> conv(64,128,3,2), bn, relu -> [N, 128, 80, 80]
        self.conv_160_80_1 = self.conv_bn_relu(64, 128, 3, 2, 1)
        # [N, 128, 80, 80] -> conv(128,128,3,1), bn, relu -> [N, 128, 80, 80]
        self.conv_80_80_1 = self.conv_bn_relu(128, 128, 3, 1, 1)
        # [N, 128, 80, 80] -> conv(128,128,3,1), bn, relu -> [N, 128, 80, 80]
        self.conv_80_80_2 = self.conv_bn_relu(128, 128, 3, 1, 1)

        # [N, 128, 80, 80] -> conv(128,256,3,2), bn, relu -> [N, 256, 40, 40]
        self.conv_80_40_1 = self.conv_bn_relu(128, 256, 3, 2, 1)
        # [N, 256, 40, 40] -> conv(256,256,3,1), bn, relu -> [N, 256, 40, 40]
        self.conv_40_40_1 = self.conv_bn_relu(256, 256, 3, 1, 1)
        # [N, 256, 40, 40] -> conv(256,256,3,1), bn, relu -> [N, 256, 40, 40]
        self.conv_40_40_2 = self.conv_bn_relu(256, 256, 3, 1, 1)

        # [N, 256, 40, 40] -> conv(256,512,3,2), bn, relu -> [N, 512, 20, 20]
        self.conv_40_20_1 = self.conv_bn_relu(256, 512, 3, 2, 1)
        # [N, 512, 20, 20] -> conv(512,512,3,1), bn, relu -> [N, 512, 20, 20]
        self.conv_20_20_1 = self.conv_bn_relu(512, 512, 3, 1, 1)
        # [N, 512, 20, 20] -> conv(512,512,3,1), bn, relu -> [N, 512, 20, 20]
        self.conv_20_20_2 = self.conv_bn_relu(512, 512, 3, 1, 1)

        # [N, 512, 20, 20] -> conv(512,256,3,2), bn, relu -> [N, 256, 10, 10]
        self.conv_20_10_1 = self.conv_bn_relu(512, 256, 3, 2, 1)
        # ------------------ Part 1  ------------------ #

        # ------------------ Part 1.a  ------------------ #
        # [N, 256, 10, 10] -> conv(256,256,1,1), bn, relu -> [N, 256, 10, 10]
        self.conv_10_10_1 = self.conv_bn_relu(256, 256, 1, 1, 0)

        # [N, 256, 10, 10] -> conv(256,256,3,2), bn, relu -> [N, 256, 5, 5]
        self.conv_10_5_1 = self.conv_bn_relu(256, 256, 3, 2, 1)

        # ------------------ Part 1.a.a  ------------------ #
        # [N, 256, 5, 5] -> conv(256,256,1,1), bn, relu -> [N, 256, 5, 5]
        self.conv_5_5_1 = self.conv_bn_relu(256, 256, 1, 1, 0)
        # [N, 256, 5, 5] -> conv(256,256,3,1), bn, relu -> [N, 256, 3, 3]
        self.conv_5_3_1 = self.conv_bn_relu(256, 256, 3, 1, 0)

        # ------------------ Part 1.a.a.a  ------------------ #
        # [N, 256, 3, 3] -> conv(256,256,1,1), bn, relu -> [N, 256, 3, 3]
        self.conv_3_3_1 = self.conv_bn_relu(256, 256, 1, 1, 0)

        # [N, 256, 3, 3] -> conv(256,256,3,1), bn, relu -> [N, 256, 1, 1]
        self.conv_3_1_1 = self.conv_bn_relu(256, 256, 3, 1, 0)

        # ------------------ Part 1.a.a.a.a  ------------------ #
        # [N, 256, 1, 1] -> conv(256,16,1,1) -> [N, 16, 1]
        self.conv_1_1_1 = nn.Sequential(nn.Conv2d(256, 16, 1, 1, 0)) # no bn or relu

        # ------------------ Part 1.b.a  ------------------ #
        # [N, 256, 10, 10] -> conv(256,16,3,1) -> [N, 16, 10, 10]
        self.conv_10_10_2 = nn.Sequential(nn.Conv2d(256, 16, 3, 1, 1)) # no bn or relu

        # ------------------ Part 1.b.b  ------------------ #
        # [N, 256, 10, 10] -> conv(256,16,3,1) -> [N, 16, 10, 10]
        self.conv_10_10_3 = nn.Sequential(nn.Conv2d(256, 16, 3, 1, 1)) # no bn or relu

        # ------------------ Part 1.a.b.a  ------------------ #
        # [N, 256, 5, 5] -> conv(256,16,3,1) -> [N, 16, 5, 5]
        self.conv_5_5_2 = nn.Sequential(nn.Conv2d(256, 16, 3, 1, 1)) # no bn or relu

        # ------------------ Part 1.a.b.b  ------------------ #
        # [N, 256, 5, 5] -> conv(256,16,3,1) -> [N, 16, 5, 5]
        self.conv_5_5_3 = nn.Sequential(nn.Conv2d(256, 16, 3, 1, 1)) # no bn or relu

        # ------------------ Part 1.a.a.b.a  ------------------ #
        # [N, 256, 3, 3] -> conv(256,16,3,1) -> [N, 16, 3, 3]
        self.conv_3_3_2 = nn.Sequential(nn.Conv2d(256, 16, 3, 1, 1)) # no bn or relu
        # ------------------ Part 1.a.a.b.a  ------------------ #
        # [N, 256, 3, 3] -> conv(256,16,3,1) -> [N, 16, 3, 3]
        self.conv_3_3_3 = nn.Sequential(nn.Conv2d(256, 16, 3, 1, 1)) # no bn or relu

        # ------------------ Part 1.a.a.a.B  ------------------ #
        # [N, 256, 1, 1] -> conv(256,16,1,1) -> [N, 16, 1]
        self.conv_1_1_2 = nn.Sequential(nn.Conv2d(256, 16, 1, 1, 0)) # no bn or relu


    def conv_bn_relu(self, cin, cout, ksize, stride, padding):
        # conv (cin = tbd, cout = tbd,  ksize = tbd, stride = tbd, padding = tbd) for each layer
        # build a convolution - batch normalisation-relu block
        # cin:  number of input channels
        # cout: number of output channels
        # ksize: kernel size
        # stride: stride
        # padding: padding

        return nn.Sequential(
            nn.Conv2d(cin, cout, kernel_size=ksize, stride=stride, padding=padding, bias=True),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True)
        )


    def forward(self, x):
        #input:
        #x -- images, [batch_size, 3, 320, 320]

        # x = x/255.0 #normalize image. If you already normalized your input image in the dataloader, remove this line.

        #TODO: define forward

        #------------------- Extract Features ------------------- #
        print("-" * 70)
        x = self.conv_320_160_1(x)
        print("After 320->160 we have:  ", x.shape)
        x = self.conv_160_160_1(x)
        print("After 160->160 (1) we have:  ", x.shape)
        x = self.conv_160_160_2(x)
        print("After 160->160 (2) we have:  ", x.shape)
        x = self.conv_160_80_1(x)
        print("After 160->80 we have:  ", x.shape)
        x = self.conv_80_80_1(x)
        print("After 80->80 (1) we have:  ", x.shape)
        x = self.conv_80_80_2(x)
        print("After 80->80 (2) we have:  ", x.shape)
        x = self.conv_80_40_1(x)
        print("After 80->40 we have:  ", x.shape)
        x = self.conv_40_40_1(x)
        print("After 40->40 (1) we have:  ", x.shape)
        x = self.conv_40_40_2(x)
        print("After 40->40 (2) we have:  ", x.shape)
        x = self.conv_40_20_1(x)
        print("After 40->20 we have:  ", x.shape)
        x = self.conv_20_20_1(x)
        print("After 20->20 (1) we have:  ", x.shape)
        x = self.conv_20_20_2(x)
        print("After 20->20 (2) we have:  ", x.shape)
        x = self.conv_20_10_1(x)
        print("After 20->10 we have:  ", x.shape)

        # ------------------------------------------------------ #

        # ------------------- Branches ------------------- #

        x_10_10_a = self.conv_10_10_1(x)
        print("After 10->10 (1) we have:  ", x_10_10_a.shape)
        x_10_10_ba = self.conv_10_10_2(x) # bbox 10x10
        print("BB 10->10 (2) we have:  ", x_10_10_ba.shape)
        x_10_10_bb = self.conv_10_10_3(x) # confidence 10x10
        print("Confidence 10->10 (3) we have:  ", x_10_10_bb.shape)


        x_10_5_a = self.conv_10_5_1(x_10_10_a)
        print("After 10->5 (1) we have:  ", x_10_5_a.shape)

        x_5_5_a = self.conv_5_5_1(x_10_5_a)
        print("After 5->5 (1) we have:  ", x_5_5_a.shape)
        x_5_5_ba = self.conv_5_5_2(x_10_5_a) # bbox 5x5
        print("BB 5->5 (2) we have:  ", x_5_5_ba.shape)
        x_5_5_bb = self.conv_5_5_3(x_10_5_a) # confidence 5x5
        print("Confidence 5->5 (3) we have:  ", x_5_5_bb.shape)

        x_5_3_a = self.conv_5_3_1(x_5_5_a)
        print("After 5->3 (1) we have:  ", x_5_3_a.shape)

        x_3_3_a = self.conv_3_3_1(x_5_3_a)
        print("After 3->3 (1) we have:  ", x_3_3_a.shape)
        x_3_3_ba = self.conv_3_3_2(x_5_3_a) # bbox 3x3
        print("BB 3->3 (2) we have:  ", x_3_3_ba.shape)
        x_3_3_bb = self.conv_3_3_3(x_5_3_a) # confidence 3x3
        print("Confidence 3->3 (3) we have:  ", x_3_3_bb.shape)

        x_3_1_a = self.conv_3_1_1(x_3_3_a)
        print("After 3->1 (1) we have:  ", x_3_1_a.shape)
        x_1_1_a = self.conv_1_1_1(x_3_1_a) # bbox 1x1
        print("BB 1->1 (1) we have:  ", x_1_1_a.shape)
        x_1_1_b = self.conv_1_1_2(x_3_1_a) # confidence 1x1
        print("Confidence 1->1 (2) we have:  ", x_1_1_b.shape)
        print("-" * 70)

        # ------------------------------------------------------ #

        # ---------------Bounding boxes Reshape -> Concatenate -> Permute -> Reshape --------------------- #
        x_10_ba_reshape = x_10_10_ba.reshape(x.size(0), 16, -1) # [N, 16, 100]
        x_5_ba_reshape = x_5_5_ba.reshape(x.size(0), 16, -1)  # [N, 16, 25]
        x_3_ba_reshape = x_3_3_ba.reshape(x.size(0), 16, -1)  # [N, 16, 9]
        x_1_ba_reshape = x_1_1_a.reshape(x.size(0), 16, -1)  # [N, 16, 1]
        print("-" * 70)
        print("Bounding boxes reshape:  ", x_10_ba_reshape.shape, x_5_ba_reshape.shape, x_3_ba_reshape.shape,x_1_ba_reshape.shape)

        # concatenate along spatial axis (dim = 2)
        # [N,16,135]
        bb_box_concatenate = torch.cat([x_10_ba_reshape, x_5_ba_reshape, x_3_ba_reshape, x_1_ba_reshape], dim=2)
        print("After concatenation, shape: ", bb_box_concatenate.shape)

        # permute to [N, 135, 16] so that each box is grouped together
        bb_box_permute = bb_box_concatenate.permute(0, 2, 1)
        print("After permute, shape: ", bb_box_permute.shape)

        # now we split the 16 channels = 4 bounding boxes class x 4 coords x y w h
        bboxes = bb_box_permute.reshape(x.size(0), -1, 4)  # [N,540,4]
        print("Final: ", bboxes.shape)
        print("-" * 70)
        # ------------------------------------------------------ #

        # ---------------Confidence Reshape -> Concatenate -> Permute -> Reshape --------------------- #
        x_10_bb_reshape = x_10_10_bb.reshape(x.size(0), 16, -1)  # [N, 16, 100]
        x_5_bb_reshape = x_5_5_bb.reshape(x.size(0), 16, -1) # [N,16,25]
        x_3_bb_reshape = x_3_3_bb.reshape(x.size(0), 16, -1) # [N,16,9]
        x_1_bb_reshape = x_1_1_b.reshape(x.size(0), 16, -1) # [N,16,1]
        print("-" * 70)
        print("Confidence boxes reshape:  ", x_10_bb_reshape.shape, x_5_bb_reshape.shape, x_3_bb_reshape.shape,x_1_bb_reshape.shape)

        # [N,16,135]
        confidence_concatenate = torch.cat([x_10_bb_reshape, x_5_bb_reshape, x_3_bb_reshape, x_1_bb_reshape], dim=2)
        print("After concatenation, shape: ", confidence_concatenate.shape)

        # [N, 135, 16]
        confidence_permute = confidence_concatenate.permute(0, 2, 1)
        print("After permute, shape: ", confidence_permute.shape)

        # reshape
        # [N,540,num_classes]
        confidence = confidence_permute.reshape(x.size(0), -1, self.class_num)
        print("Final: ", confidence.shape)
        print("-" * 70)

        # softmax
        #should you apply softmax to confidence? (search the pytorch tutorial for F.cross_entropy.) If yes, which dimension should you apply softmax?

        # Ans: No, we should not apply softmax to confidence here in model because it pass through cross entropy
        # torch.nn.functional.cross_entropy() already applies log softmax internally before computing loss
        # So, if we re-apply softmax here, we would end up applying it 2 times which would not give best training results
        # F.cross_entropy internally does: log_softmax(x) → negative log likelihood

        #sanity check: print the size/shape of the confidence and bboxes, make sure they are as follows:
        #confidence - [batch_size,4*(10*10+5*5+3*3+1*1),num_of_classes]
        #bboxes - [batch_size,4*(10*10+5*5+3*3+1*1),4]

        print("-"*70)
        print("Confidence shape is: ", confidence.shape)
        print("Bounding boxes shape: ", bboxes.shape)
        print("-"*70)

        # using bce so apply softmax
        # confidence = F.softmax(confidence, dim=-1)

        confidence = torch.sigmoid(confidence)

        return confidence,bboxes



