import math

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
import numpy as np
import os
import cv2
from wandb.sdk.lib.retry import retriable
import torchvision.transforms.functional as TF
import albumentations as A
from albumentations.pytorch import ToTensorV2  # >>> CHANGED: Albumentations wrapper to convert image to tensor


def get_bounding_box(center_x, center_y, width, height):
    # get the left/right, top/bottom boundaries of the cell
    # *<---*--->*
    left_bound = center_x - width/2
    right_bound = center_x + width/2
    top_bound = center_y - height/2
    bottom_bound = center_y + height/2

    # check if they crossed image boundaries - if so, assign to min/max values
    if left_bound < 0:
        left_bound = 0.0
    if right_bound > 1:
        right_bound = 1.0
    if top_bound < 0:
        top_bound = 0.0
    if bottom_bound > 1:
        bottom_bound = 1.0

    # create the box with the calculated coordinates
    # [x_center, y_center, box_width, box_height, x_min, y_min, x_max, y_max]
    box = [center_x, center_y, width, height, left_bound, top_bound, right_bound, bottom_bound]

    return box


#generate default bounding boxes
def default_box_generator(layers, large_scale, small_scale):
    #input:
    #layers      -- a list of sizes of the output layers. in this assignment, it is set to [10,5,3,1].
    #large_scale -- a list of sizes for the larger bounding boxes. in this assignment, it is set to [0.2,0.4,0.6,0.8].
    #small_scale -- a list of sizes for the smaller bounding boxes. in this assignment, it is set to [0.1,0.3,0.5,0.7].

    #output:
    #boxes -- default bounding boxes, shape=[box_num,8]. box_num=4*(10*10+5*5+3*3+1*1) for this assignment.

    #TODO:
    #create an numpy array "boxes" to store default bounding boxes
    #you can create an array with shape [10*10+5*5+3*3+1*1,4,8], and later reshape it to [box_num,8]
    #the first dimension means number of cells, 10*10+5*5+3*3+1*1
    #the second dimension 4 means each cell has 4 default bounding boxes.
    #their sizes are [ssize,ssize], [lsize,lsize], [lsize*sqrt(2),lsize/sqrt(2)], [lsize/sqrt(2),lsize*sqrt(2)],
    #where ssize is the corresponding size in "small_scale" and lsize is the corresponding size in "large_scale".
    #for a cell in layer[i], you should use ssize=small_scale[i] and lsize=large_scale[i].
    #the last dimension 8 means each default bounding box has 8 attributes: [x_center, y_center, box_width, box_height, x_min, y_min, x_max, y_max]

    # create a numpy array "boxes" to store default bounding boxes
    boxes = []

    for layer_i, size_layer in enumerate(layers): # looping through each layer of feature map

        # getting the small/large scale size for current (ith) layer
        small_size_i = small_scale[layer_i]
        large_size_i = large_scale[layer_i]

        # how far apart centers occur in norm coords - e.g., if size_layer = 10, then each center is spaced by 1/10
        # also grid dims - width and height (?)
        step_size = 1.0 / size_layer

        # we loop through each cell in the map grid
        # 10x10 layer going through each (i = 0, j = 0), (i = 0, j = 1), ... , (i = 9, j = 9)
        for i in range(size_layer):
            for j in range(size_layer):

                # i*step_size gives us the left edge of the current cell
                # 1.0/2*step_size added to move to the center which is adding half the current step size
                center_x = j*step_size + 1.0/2*step_size
                center_y = i*step_size + 1.0/2*step_size

                # each cell has 4 default bounding boxes
                # small size[ssize,ssize]
                box_1 = get_bounding_box(center_x, center_y, small_size_i, small_size_i)
                boxes.append(box_1)
                # large size [lsize,lsize]
                box_2 = get_bounding_box(center_x, center_y, large_size_i, large_size_i)
                boxes.append(box_2)
                # large size rectangle with dims[lsize*sqrt(2),lsize/sqrt(2)]
                box_3 = get_bounding_box(center_x, center_y, large_size_i*math.sqrt(2), large_size_i*1.0/math.sqrt(2))
                boxes.append(box_3)
                # large size rectangle with dims[lsize/sqrt(2),lsize*sqrt(2)]
                box_4 = get_bounding_box(center_x, center_y, large_size_i*1.0/math.sqrt(2), large_size_i * 1.0*math.sqrt(2))
                boxes.append(box_4)

    # since each box is a list of 8 elements, we reshape it to [box_num,8] (2D) - instructions above
    boxes = np.array(boxes)
    return boxes

#this is an example implementation of IOU.
#It is different from the one used in YOLO, please pay attention.
#you can define your own iou function if you are not used to the inputs of this one.
def iou(boxs_default, x_min,y_min,x_max,y_max):
    #input:
    #boxes -- [num_of_boxes, 8], a list of boxes stored as [box_1,box_2, ...], where box_1 = [x1_center, y1_center, width, height, x1_min, y1_min, x1_max, y1_max].
    #x_min,y_min,x_max,y_max -- another box (box_r)

    #output:
    #ious between the "boxes" and the "another box": [iou(box_1,box_r), iou(box_2,box_r), ...], shape = [num_of_boxes]

    # np.minimum(boxs_default[:,6],x_max) = min(x1_max, x_max) = intersection of 2 boxes right edge is the minimum of right edges
    # np.maximum(boxs_default[:, 4], x_min) = max(x1_min, x_min) = intersection of 2 boxes left edge is the maximum of right edges
    # clip to 0 to avoid negative area situations - e.g., Default box: xmin=0.7, xmax=0.9, round truth box: xmin=0.1, xmax=0.5, area = 0.2 - not applicable
    inter = (np.maximum(np.minimum(boxs_default[:,6],x_max)-np.maximum(boxs_default[:,4],x_min),0)*
             np.maximum(np.minimum(boxs_default[:,7],y_max)-np.maximum(boxs_default[:,5],y_min),0))
    # area for default box
    area_a = (boxs_default[:,6]-boxs_default[:,4])*(boxs_default[:,7]-boxs_default[:,5])
    # area for another box
    area_b = (x_max-x_min)*(y_max-y_min)
    # Union to avoid double counting intersection part A U B - (A inter B)
    union = area_a + area_b - inter
    # Add small epsilon (1e-8) to avoid division by zero
    return inter/np.maximum(union,1e-8)


def iou_non_max_supp(box_1,box_2):
    x_min = max(box_1[0],box_2[0])
    y_min = max(box_1[1],box_2[1])
    x_max = min(box_1[2],box_2[2])
    y_max = min(box_1[3],box_2[3])

    # calc the intersection
    intersection_w = max(0, x_max - x_min)
    intersection_h = max(0, y_max - y_min)

    intersection = intersection_w * intersection_h

    # calc area
    area_1 = (box_1[2] - box_1[0]) * (box_1[3] - box_1[1])
    area_2 = (box_2[2] - box_2[0]) * (box_2[3] - box_2[1])

    # calculate union
    union = area_1 + area_2 - intersection
    union = max(union,1e-8)

    return intersection / union


def match(ann_box,ann_confidence,boxs_default,threshold,cat_id,x_min,y_min,x_max,y_max):
    #input:
    #ann_box                 -- [num_of_boxes,4], ground truth bounding boxes to be updated
    #ann_confidence          -- [num_of_boxes,number_of_classes], ground truth class labels to be updated
    #boxs_default            -- [num_of_boxes,8], default bounding boxes
    #threshold               -- if a default bounding box and the ground truth bounding box have iou>threshold, then this default bounding box will be used as an anchor
    #cat_id                  -- class id, 0-cat, 1-dog, 2-person
    #x_min,y_min,x_max,y_max -- bounding box

    #compute iou between the default bounding boxes and the ground truth bounding box
    # computing IOU of all default boxes with the current ground truth box
    ious = iou(boxs_default, x_min,y_min,x_max,y_max)

    # find which default boxes have IOU greater than threshold
    ious_true = ious>threshold
    #TODO:
    #update ann_box and ann_confidence, with respect to the ious and the default bounding boxes.
    #if a default bounding box and the ground truth bounding box have iou>threshold, then we will say this default bounding box is carrying an object.
    #this default bounding box will be used to update the corresponding entry in ann_box and ann_confidence

    #TODO:
    #make sure at least one default bounding box is used
    # find the index in ious_true with max iou value even if it is below threshold and assign true
    max_iou_index = np.argmax(ious)
    ious_true[max_iou_index] = True

    eps = 1e-8 # to avoid division by zero

    #update ann_box and ann_confidence (do the same thing as above)
    for i, iou_true in enumerate(ious_true):
        if iou_true:
            # get the default box coordinates (center_i, center_j, width and height)
            # 8 attributes: [x_center, y_center, box_width, box_height, x_min, y_min, x_max, y_max]
            default_box_center_i = boxs_default[i, 0] # x_center
            default_box_center_j = boxs_default[i, 1] # y_center
            default_box_width = boxs_default[i, 2] # box_width
            default_box_height = boxs_default[i, 3] # box_height

            # x_min,y_min,x_max,y_max -- bounding box
            # calculate gt bounding box center and side sizes - center = xmin/ymin + width/height
            # width  = (x_max - x_min)/2.0, height = (y_max - y_min)/2.0
            gt_width =  x_max - x_min
            gt_width = max(gt_width, eps)
            gt_height = y_max - y_min
            gt_height = max(gt_height, eps)
            gt_box_center_i = x_min + (gt_width)/2.0
            gt_box_center_j = y_min + (gt_height)/2.0

            # computing ssd regression targets - offsets relative to the dafault box
            tx = (gt_box_center_i - default_box_center_i)/default_box_width
            ty = (gt_box_center_j - default_box_center_j)/default_box_height
            tw = np.log(gt_width/default_box_width + eps)
            th = np.log(gt_height/default_box_height + eps)

            # updating ann gt targets
            ann_box[i] = [tx,ty,tw,th]

            # updating class confidence
            ann_confidence[i, :] = 0 # set everything to zero first - resetting
            ann_confidence[i, cat_id] = 1 # assign cat object class

    # # make sure at least one default bounding box is used
    # # find the index in ious_true with max iou value even if it is below threshold and assign true
    # max_iou_index = np.argmax(ious)
    # ious_true[max_iou_index] = True
    #
    # # getting the default box coordinates
    # default_box_center_i = boxs_default[max_iou_index, 0]
    # default_box_center_j = boxs_default[max_iou_index, 1]
    # default_box_width = boxs_default[max_iou_index, 2]
    # default_box_height = boxs_default[max_iou_index, 3]
    #
    # # compute ground truth box center and sizes
    # gt_width = x_max - x_min
    # gt_height = y_max - y_min
    # gt_box_center_i = x_min + gt_width /2.0
    # gt_box_center_j = y_min + gt_height /2.0
    #
    # # compute SSD regression targets
    # tx = (gt_box_center_i - default_box_center_i) / default_box_width
    # ty = (gt_box_center_j - default_box_center_j) / default_box_height
    # tw = np.log(gt_width / default_box_width + eps)
    # th = np.log(gt_height / default_box_height + eps)
    #
    # # updating ann gt targets
    # ann_box[max_iou_index] = [tx, ty, tw, th]
    #
    # # updating class confidence
    # ann_confidence[max_iou_index, :] = 0 # set everything to zero first - resetting
    # ann_confidence[max_iou_index, cat_id] = 1 # assign cat object class


class COCO(torch.utils.data.Dataset):
    def __init__(self, imgdir, anndir, class_num, boxs_default, train = True, image_size=320):
        self.train = train #  whether this dataset is for training or validation
        self.imgdir = imgdir # directory where images are stored
        self.anndir = anndir # directory with annotation txt files
        self.class_num = class_num # number of object classes incl backg

        #overlap threshold for deciding whether a bounding box carries an object or no
        self.threshold = 0.5
        self.boxs_default = boxs_default
        self.box_num = len(self.boxs_default)

        # self.img_names = os.listdir(self.imgdir)
        self.img_names = [f for f in os.listdir(self.imgdir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        self.image_size = image_size

        # define Albumentations augmentation pipeline
        if self.train:
            self.transform = A.Compose([
                # A.RandomResizedCrop(size=(self.image_size, self.image_size), scale=(0.7, 1.0), ratio=(0.75, 1.33)), # random cropping, and resizing
                A.BBoxSafeRandomCrop(erosion_rate=0.1, p=1.0), # ensures all boxes remain valid
                A.HorizontalFlip(p=0.5), # random hflips
                A.VerticalFlip(p=0.5), # random hflips
                # A.RandomBrightnessContrast(p=0.5), # random brightness/contrast
                # A.HueSaturationValue(p=0.4),
                # A.GaussianBlur(p=0.2),
                A.Resize(height=self.image_size, width=self.image_size), # ensure uniform size
            ],
            # format='yolo' - [x_center, y_center, width, height] normalized (Albumentations handles conversion internally)
            bbox_params=A.BboxParams(format='albumentations', label_fields=['class_labels']))
        else:
            # validation phase -  only resize and normalize
            self.transform = A.Compose([
                A.Resize(height=self.image_size, width=self.image_size)
            ],
            bbox_params=A.BboxParams(format='albumentations', label_fields=['class_labels']))
        #notice:
        #you can split the dataset into 90% training and 10% validation here, by slicing self.img_names with respect to self.train
        # self.img_names = self.img_names[:int(0.9*len(self.img_names))] -> [0:9] training -> 90% training
        # self.img_names = self.img_names[int(0.9*len(self.img_names)): ] -> [9:] validation -> 10% validation

    def __len__(self):
        return len(self.img_names)
    #
    # def random_crop(self, image, bb_boxes):
    #     # Perform random cropping and update normalized bounding boxes
    #     # read original spatial size from tensor shape
    #     num_channels, height, width = image.shape[0], image.shape[1], image.shape[2]
    #
    #     # #1 choosing random crop size between 0.5 and 1.0 >=50% of og size
    #     scale = float(np.random.uniform(0.5, 1.0))
    #     # compute integer crop height/width from scale
    #     crop_height = max(2, int(round(height * scale)))
    #     crop_width = max(2, int(round(width * scale)))
    #
    #     # to vary aspect ratio get a factor in [0.75, 1.33] -> prevents all crops from being sq
    #     # keep crop dims bounded by original width and height
    #     aspect_r = float(np.random.uniform(0.75, 1.33))
    #     # attempt to make crop_w proportional to crop_h via aspect, clip to width
    #     alt_crop_width = int(round(crop_height * aspect_r))
    #     if alt_crop_width < width and alt_crop_width >= 2:
    #         crop_width = alt_crop_width
    #     # ensure crop size does not exceed image dims
    #     crop_width = min(crop_width, width)
    #     crop_height = min(crop_height, height)
    #
    #     # #2 choosing random crop location - top-left corner for the crop inside original image
    #     # left in [0, width - crop_width], top in [0, height - crop_height]
    #     if width - crop_width > 0:
    #         left = int(np.random.randint(0, width - crop_width + 1))
    #     else:
    #         left = 0
    #     if height - crop_height > 0:
    #         top = int(np.random.randint(0, height - crop_height + 1))
    #     else:
    #         top = 0
    #
    #     # # 3 crop the image in pixel coordinates
    #     # image is [C,H,W], crop as image[:, top:top+crop_height, left:left+crop_width]
    #     cropped = image[:, top: top + crop_height, left: left + crop_width].clone()
    #
    #     # # 4 converting norm bb_box coords (relative to original width,height) into pixel coords
    #     # + shift into cropped coordinate system + clip + exclude boxes that fall outside the crop
    #     new_boxes = []
    #     for (norm_x_min, norm_y_min, norm_x_max, norm_y_max, class_id) in bb_boxes:
    #         # bb_boxes storeed as normalised coords - convert to pixel coords
    #         x_min_pixel = norm_x_min * width
    #         y_min_pixel = norm_y_min * height
    #         x_max_pixel = norm_x_max * width
    #         y_max_pixel = norm_y_max * height
    #
    #         # shift into crop coordinates - move from (0,0) to (left, top)
    #         xmin_shift = x_min_pixel - left
    #         ymin_shift = y_min_pixel - top
    #         xmax_shift = x_max_pixel - left
    #         ymax_shift = y_max_pixel - top
    #
    #         # clip coordinates to the crop box [0, crop_w] x [0, crop_h] - prevent from coords going outside cropped region
    #         x_min_clipped = max(0.0, min(crop_width, xmin_shift))
    #         y_min_clipped = max(0.0, min(crop_height, ymin_shift))
    #         x_max_clipped = max(0.0, min(crop_width, xmax_shift))
    #         y_max_clipped = max(0.0, min(crop_height, ymax_shift))
    #
    #         # compute clipped width/height (in pixels)
    #         box_width = x_max_clipped - x_min_clipped
    #         box_height = y_max_clipped - y_min_clipped
    #
    #         # skip boxes that no longer exist in crop
    #         if box_width <= 0.0 or box_height <= 0.0:
    #             # skip this box (crop removed the object)
    #             continue
    #
    #         # convert clipped coords back to normalized coordinates relative to the crop size
    #         norm_x_min_new = x_min_clipped / float(crop_width)
    #         norm_y_min_new = y_min_clipped / float(crop_height)
    #         norm_x_max_new = x_max_clipped / float(crop_width)
    #         norm_y_max_new = y_max_clipped / float(crop_height)
    #
    #         # append updated box with same class id
    #         new_boxes.append([norm_x_min_new, norm_y_min_new, norm_x_max_new, norm_y_max_new, class_id])
    #
    #     # if cropping removed all objects and boxes, discard crop + return og image and boxes
    #     if len(new_boxes) == 0:
    #         return image, bb_boxes  # no change
    #
    #     # # 5 resize cropped patch back to og height x width to keep network input shape consistent
    #     # using bilinear interpolation for resizing.
    #     # F.interpolate expects a mini-batch [N,C,H,W], so add and remove batch dim
    #     cropped_batch = cropped.unsqueeze(0)  # shape [1, C, crop_h, crop_w]
    #     resized = F.interpolate(cropped_batch, size=(height, width), mode='bilinear', align_corners=False)
    #     image_out = resized.squeeze(0)  # shape back to [3, 320, 320]
    #
    #     return image_out, new_boxes
    #
    # def random_augment(self, image, bb_boxes):
    #     # randomly pick an augmentation mode
    #     random_augment_mode = np.random.randint(0, 4)
    #     if random_augment_mode == 0: # do a vertical flip
    #         image = torch.flip(image, dims=[1]) # flip along height dimension
    #         bb_boxes = [[i_min, 1 - j_max, i_max, 1 - j_min, class_id] for i_min, j_min, i_max, j_max, class_id in bb_boxes] # update bounding boxes for this vertical flip
    #
    #     elif random_augment_mode == 1: # do a horozontal flip
    #         image = torch.flip(image, dims=[2]) # flip along width dimension
    #         bb_boxes = [[1 - i_max, j_min, 1 - i_min, j_max, class_id] for i_min, j_min, i_max, j_max, class_id in bb_boxes] # update bounding boxes for this horizontal flip
    #
    #     elif random_augment_mode == 2: # rotate image
    #         # random rotation angle from 90, 180, 270 deg clockwise
    #         random_angle = np.random.choice([90, 180, 270])
    #         # to prevent change in image size to keep using normalised coordinates that correspond exactly - expand = False
    #         image = TF.rotate(image, random_angle, expand=False)
    #         bb_boxes = self.rotate_bboxes(bb_boxes, random_angle) # update bounding boxes for rotation
    #     elif random_augment_mode == 3:
    #         # crop then resize back and update boxes
    #         # image and bb_boxes are in norm coords for boxes and torch image for pixels
    #         image, bb_boxes = self.random_augment(image, bb_boxes)
    #     else:  # gamma correction - bounding boxes remain unchanged
    #         gamma = np.random.uniform(0.7, 1.7)  # random brightness
    #         image = TF.adjust_gamma(image, gamma=gamma)
    #
    #     return image, bb_boxes
    #
    # def rotate_bboxes(self, bb_boxes, random_angle):
    #     # update bounding boxes by [90, 180, 270] degrees
    #     rotated_bboxes = []
    #     for i_min, j_min, i_max, j_max, class_id in bb_boxes:
    #         if random_angle == 90: # 90 degrees clockwise
    #             rotated_bboxes.append([j_min, 1 - i_max, j_max, 1 - i_min, class_id])
    #         elif random_angle == 180: # 180 degrees
    #             rotated_bboxes.append([1-i_max, 1-j_max, 1-i_min, 1-j_min, class_id])
    #         elif random_angle == 270: # 270 degrees
    #             rotated_bboxes.append([1 - j_max, i_min, 1 - j_min, i_max, class_id])
    #
    #     return rotated_bboxes
    #

    def __getitem__(self, index):
        # initialize annotation arrays
        # shape: [num_default_boxes, 4], each row: [tx, ty, tw, th] for ssd reg
        ann_box = np.zeros([self.box_num, 4], np.float32)
        # stores class labels for each default box
        # [num_default_boxes, class_num]
        ann_confidence = np.zeros([self.box_num, self.class_num], np.float32)
        # one-hot vectors with four classes
        # [1,0,0,0] -> cat
        # [0,1,0,0] -> dog
        # [0,0,1,0] -> person
        # [0,0,0,1] -> background

        ann_confidence[:, -1] = 1  #the default class for all cells is set to "background"

        # get image file name
        img_name = self.imgdir + self.img_names[index]
        # check existence later !! (todo)
        ann_name = None
        if self.anndir is not None:  # anndir is None for test set
            ann_name = self.anndir + self.img_names[index][:-3] + "txt"

        # TODO:
        # 1. prepare the image [3,320,320], by reading image "img_name" first.
        # 2. prepare ann_box and ann_confidence, by reading txt file "ann_name" first.
        # 3. use the above function "match" to update ann_box and ann_confidence, for each bounding box in "ann_name".
        # 4. Data augmentation. You need to implement random cropping first. You can try adding other augmentations to get better results.

        # to use function "match":
        # match(ann_box,ann_confidence,self.boxs_default,self.threshold,class_id,x_min,y_min,x_max,y_max)
        # where [x_min,y_min,x_max,y_max] is from the ground truth bounding box, normalized with respect to the width or height of the image.

        # note: please make sure x_min,y_min,x_max,y_max are normalized with respect to the width or height of the image.
        # For example, point (x=100, y=200) in a image with (width=1000, height=500) will be normalized to (x/width=0.1,y/height=0.4)

        # ------------------- 1. Load and prepare image -------------------= #
        # 1. prepare the image [3,320,320], by reading image "img_name" first.
        image = cv2.imread(img_name)
        if image is None:
            raise ValueError(f"Failed to load image: {img_name}")

        # default is bgr -> need to convert to rgb
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # get original height and width before resizing for proper normalization
        height_before, width_before, _ = image.shape

        # resize to [320,320]
        image = cv2.resize(image, (self.image_size, self.image_size))
        # convert to float
        image = image.astype(np.float32) / 255.0  # Normalize to [0, 1]

        # to get the exact format [3,320,320] = [channel, h, w]
        # image = np.transpose(image, [2, 0, 1])

        # ------------------- 2. Load bounding boxes ------------------- #
        bb_boxes = []

        # 2. prepare ann_box and ann_confidence, by reading txt file "ann_name" first.
        if ann_name and os.path.exists(ann_name):
            with open(ann_name, 'r') as f:
                lines_bb = f.readlines() # read the lines each line corresponding to a bounding box
            # go over all ground truth boxes
            for line_bb in lines_bb:
                if not line_bb.strip():
                    continue # skip the line that are empty
                # get rid of invisible characters and split at space
                parts = line_bb.strip().split(' ')
                id_class = int(parts[0]) # initialise the class id

                # get coordinates
                x1 = min(float(parts[1]), float(parts[3])) # top left x coord
                x2 = max(float(parts[1]), float(parts[3])) # bottom right x coord
                y1 = min(float(parts[2]), float(parts[4])) # top left y coord
                y2 = max(float(parts[2]), float(parts[4])) # bottom right y coord

                # normalize to [0, 1]
                x_min = x1 / width_before
                x_max = x2 / width_before
                y_min = y1 / height_before
                y_max = y2 / height_before

                # 3. use the above function "match" to update ann_box and ann_confidence, for each bounding box in "ann_name"
                # match(ann_box,ann_confidence,boxs_default,threshold,cat_id,x_min,y_min,x_max,y_max)
                # ensure x_min < x_max and y_min < y_max
                if x_max > x_min and y_max > y_min:
                    bb_boxes.append([x_min, y_min, x_max, y_max, id_class])

        # ------------------- 3. Apply augmentations ------------------- #
        if self.train and len(bb_boxes) > 0:
            # # convert image to torch sensor
            # # to get the exact format [3,320,320] = [channel, h, w]
            # image = torch.from_numpy(image.copy()).permute(2, 0, 1)
            # image, bb_boxes = self.random_augment(image, bb_boxes)
            # image = image.numpy() # convert back to numpy after applying augmentations
            # # back to [H, W, C]
            # image = np.transpose(image, [1,2,0])
            # todo: Q9 apply Albumentations here
            # prep boxes and labels for Albumentations
            boxes_for_aug = [] # store bounding boxes in pixel coordinates
            labels_for_aug = [] # store class labels corresponding to each bounding box

            # expects bb in pixel coordinates
            for x_min, y_min, x_max, y_max, id_class in bb_boxes:
                # # ensure x_min < x_max and y_min < y_max
                # if x_max - x_min > 0 and y_max - y_min > 0:
                # albumentations with format='albumentations' - expect norm coords [0,1]
                boxes_for_aug.append([x_min, y_min, x_max, y_max])
                labels_for_aug.append(id_class) # store the class id

            # Apply transformation
            # apply albumentations
            # automatically adjusts the bounding boxes to match the transformed image
            try:
                transformed = self.transform(
                    image=image,
                    bboxes=boxes_for_aug,
                    class_labels=labels_for_aug
                )

                image = transformed['image']

                # !!boxes are already normalized from Albumentations!!
                bb_boxes = []
                for box, class_id in zip(transformed['bboxes'], transformed['class_labels']):
                    x_min, y_min, x_max, y_max = box
                    bb_boxes.append([x_min, y_min, x_max, y_max, int(class_id)])

            except Exception as e:
                # if aug fails (e.g., all boxes cropped out), use original
                print(f"Warning: Augmentation failed for image {index}: {e}")
                # keep original image and boxes
                pass
        else:
            # no bounding boxes - just apply resize transformation without bbox params
            if self.train:
                # For training without boxes, just resize
                image = cv2.resize(image, (self.image_size, self.image_size))
                image = image.astype(np.float32) / 255.0

        # ------------------- 4. Convert image to [C, H, W] format ------------------- #
        image = np.transpose(image, [2, 0, 1])

        # ------------------- 5. Match ground truth to default boxes ------------------- #
        # update ssd targets using match
        for x_min, y_min, x_max, y_max, class_id in bb_boxes:
            match(
                ann_box,
                ann_confidence,
                self.boxs_default,
                self.threshold,
                class_id,
                x_min,
                y_min,
                x_max,
                y_max
            )

        return image, ann_box, ann_confidence

