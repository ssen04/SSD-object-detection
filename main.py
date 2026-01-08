import argparse
import os
import numpy as np
import time
import cv2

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

from dataset_copy import *
from model import *
from utils import *

parser = argparse.ArgumentParser()
parser.add_argument('--test', action='store_true')
args = parser.parse_args()
# please google how to use argparse
# a short intro:
# to train: python main.py
# to test:  python main.py --test



class_num = 4  # cat dog person background

num_epochs = 25
batch_size = 32

boxs_default = default_box_generator([10, 5, 3, 1], [0.2, 0.4, 0.6, 0.8], [0.1, 0.3, 0.5, 0.7])

# Create network
# network = SSD(class_num)
# network.cuda()
# cudnn.benchmark = True

# added
import torch

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
# Create network on the device
network = SSD(class_num).to(device)
# resume training
resume_training = False
if not args.test:
    dataset = COCO("/Users/sukanya/Downloads/materials/data/data/train/images/",
                   "/Users/sukanya/Downloads/materials/data/data/train/annotations/", class_num, boxs_default,
                   train=True, image_size=320)
    dataset_test = COCO("/Users/sukanya/Downloads/materials/data/data/train/images/",
                        "/Users/sukanya/Downloads/materials/data/data/train/annotations/", class_num, boxs_default,
                        train=False, image_size=320)

    save_dir = "/Users/sukanya/Downloads/materials"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "network.pth")
    torch.save(network.state_dict(), save_path)

    # Load saved model if resuming training
    if resume_training:
        print(f"Resuming training ...")
        network.load_state_dict(torch.load(save_path, map_location=device))
        print(f"Loaded model from {save_path}")
    else:
        torch.save(network.state_dict(), save_path)

    # TODO: split the dataset into 90% training and 10% validation
    split_idx = int(0.9 * len(dataset.img_names))
    if dataset.train:
        print("Splitting 90% data for training")
        dataset.img_names = dataset.img_names[:split_idx]  # first 90% for training
    else:
        print("Splitting 10% data for validation")
        dataset_test.img_names = dataset_test.img_names[split_idx:]  # last 10% for validation

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    dataloader_test = torch.utils.data.DataLoader(dataset_test, batch_size=batch_size, shuffle=True, num_workers=0)

    optimizer = optim.Adam(network.parameters(), lr=1e-4)
    # feel free to try other optimizers and parameters.

    start_time = time.time()
    is_last_epoch = False

    for epoch in range(num_epochs):
        # TRAINING
        print("Starting training ...")
        network.train()
        # added
        print("Epoch {}/{}".format(epoch, num_epochs))

        avg_loss = 0
        avg_count = 0
        for i, data in enumerate(dataloader, 0):
            # todo: delete later
            # if i == 12:
            #     break
            # added
            print("Image {} for epoch {}/{}".format(i, epoch, num_epochs))

            images_, ann_box_, ann_confidence_ = data
            # images = images_.cuda()
            # ann_box = ann_box_.cuda()
            # ann_confidence = ann_confidence_.cuda()
            images = images_.to(device)
            ann_box = ann_box_.to(device)
            ann_confidence = ann_confidence_.to(device)

            optimizer.zero_grad()
            pred_confidence, pred_box = network(images)
            loss_net = SSD_loss(pred_confidence, pred_box, ann_confidence, ann_box)
            loss_net.backward()
            optimizer.step()

            avg_loss += loss_net.data
            avg_count += 1

        print('[%d] time: %f train loss: %f' % (epoch, time.time() - start_time, avg_loss / avg_count))

        # visualize
        # todo: comment out later
        # pred_confidence_ = pred_confidence[0].detach().cpu().numpy()
        # pred_box_ = pred_box[0].detach().cpu().numpy()

        # visualize_pred("train", pred_confidence_, pred_box_, ann_confidence_[0].numpy(), ann_box_[0].numpy(), images_[0].numpy(), boxs_default)
        # add
        # cv2.waitKey(500)  # continue immediately
        # cv2.destroyAllWindows()  # close the visualization window

        # VALIDATION
        network.eval()
        print("Starting validation ...")

        # TODO: split the dataset into 90% training and 10% validation
        # use the training set to train and the validation set to evaluate

        # Collect all validation predictions and ground truths for mAP calculation
        all_val_preds_conf = []
        all_val_preds_box = []
        all_val_gts_conf = []
        all_val_gts_box = []

        for i, data in enumerate(dataloader_test, 0):
            # todo: delete later
            # if i == 12:
            #     break
            images_, ann_box_, ann_confidence_ = data
            images = images_.to(device)
            ann_box = ann_box_.to(device)
            ann_confidence = ann_confidence_.to(device)

            with torch.no_grad():
                pred_confidence, pred_box = network(images)

            pred_confidence_ = pred_confidence.detach().cpu().numpy()
            pred_box_ = pred_box.detach().cpu().numpy()

            # Convert predictions to absolute coordinates for mAP calculation
            for b in range(pred_confidence_.shape[0]):  # batch dimension
                pred_conf_single = pred_confidence_[b]
                pred_box_single = pred_box_[b]
                ann_conf_single = ann_confidence_[b].cpu().numpy()
                ann_box_single = ann_box_[b].cpu().numpy()

                # Convert predicted offsets to absolute coordinates
                p_x = boxs_default[:, 0]
                p_y = boxs_default[:, 1]
                p_w = boxs_default[:, 2]
                p_h = boxs_default[:, 3]

                tx = pred_box_single[:, 0]
                ty = pred_box_single[:, 1]
                tw = pred_box_single[:, 2]
                th = pred_box_single[:, 3]

                abs_x = p_x + tx * p_w
                abs_y = p_y + ty * p_h
                abs_w = p_w * np.exp(tw)
                abs_h = p_h * np.exp(th)

                pred_box_abs = np.stack([
                    abs_x - abs_w / 2, abs_y - abs_h / 2,
                    abs_x + abs_w / 2, abs_y + abs_h / 2
                ], axis=1)
                pred_box_abs = np.clip(pred_box_abs, 0.0, 1.0)  # ADD THIS LINE

                # Convert ground truth offsets to absolute coordinates
                tx_gt = ann_box_single[:, 0]
                ty_gt = ann_box_single[:, 1]
                tw_gt = ann_box_single[:, 2]
                th_gt = ann_box_single[:, 3]

                abs_x_gt = p_x + tx_gt * p_w
                abs_y_gt = p_y + ty_gt * p_h
                abs_w_gt = p_w * np.exp(tw_gt)
                abs_h_gt = p_h * np.exp(th_gt)

                ann_box_abs = np.stack([
                    abs_x_gt - abs_w_gt / 2, abs_y_gt - abs_h_gt / 2,
                    abs_x_gt + abs_w_gt / 2, abs_y_gt + abs_h_gt / 2
                ], axis=1)
                ann_box_abs = np.clip(ann_box_abs, 0.0, 1.0)  # ADD THIS LINE

                # Store for mAP calculation
                all_val_preds_conf.append(pred_conf_single)
                all_val_preds_box.append(pred_box_abs)
                all_val_gts_conf.append(ann_conf_single)
                all_val_gts_box.append(ann_box_abs)

            # optional: implement a function to accumulate precision and recall to compute mAP or F1.
            # update_precision_recall(pred_confidence_, pred_box_, ann_confidence_.numpy(), ann_box_.numpy(), boxs_default,precision_,recall_,thres)

        # Compute validation mAP
        if len(all_val_preds_conf) > 0:
            all_val_preds_conf = np.concatenate(all_val_preds_conf, axis=0)
            all_val_preds_box = np.concatenate(all_val_preds_box, axis=0)
            all_val_gts_conf = np.concatenate(all_val_gts_conf, axis=0)
            all_val_gts_box = np.concatenate(all_val_gts_box, axis=0)

            if epoch == num_epochs - 1:
                is_last_epoch = True

            val_mAP = generate_mAP(all_val_preds_conf, all_val_preds_box, all_val_gts_conf, all_val_gts_box, islast_epoch=is_last_epoch)
            print('[%d] validation mAP: %f' % (epoch, val_mAP))

        # check pipeline
        print("Coming before validation visualisation ...")

        # visualize
        # todo : comment out later
        # pred_confidence_ = pred_confidence[0].detach().cpu().numpy()
        # pred_box_ = pred_box[0].detach().cpu().numpy()

        # visualize_pred("val", pred_confidence_, pred_box_, ann_confidence_[0].numpy(), ann_box_[0].numpy(), images_[0].numpy(), boxs_default)
        # cv2.waitKey(500)  # continue immediately
        # cv2.destroyAllWindows()  # close the visualization window

        # check pipeline
        print("Coming after validation visualisation ...")

        # optional: compute F1
        # F1score = 2*precision*recall/np.maximum(precision+recall,1e-8)
        # print(F1score)

        # check pipeline
        print("Coming before network saving ...")

        # save weights
        if epoch % 2 == 0:
            # save last network
            print('saving net...')
            print("Saving in " + save_path)
            torch.save(network.state_dict(), save_path)
            print("Saved in " + save_path)

        # check pipeline
        print("Coming after visualisation ...")


else:
    # TEST
    test_threshold = 0.7
    nms_overlap = 0.1  # IoU threshold for NMS

    dataset_test = COCO("/Users/sukanya/Downloads/materials/data/data/test/images/", None, class_num, boxs_default,
                        train=False, image_size=320)
    dataloader_test = torch.utils.data.DataLoader(dataset_test, batch_size=1, shuffle=False, num_workers=0)
    network.load_state_dict(torch.load('network.pth', map_location=device))
    network.eval()

    for i, data in enumerate(dataloader_test, 0):
        # todo: remove later
        # if i == 15:
        #     break
        images_, ann_box_, ann_confidence_ = data
        images = images_.to(device)
        ann_box = ann_box_.to(device)
        ann_confidence = ann_confidence_.to(device)

        pred_confidence, pred_box = network(images)

        pred_confidence_ = pred_confidence[0].detach().cpu().numpy()
        pred_box_ = pred_box[0].detach().cpu().numpy()

        # Apply NMS with reasonable thresholds
        pred_confidence_nms, pred_box_nms = non_maximum_suppression(
            pred_confidence_,
            pred_box_,
            boxs_default,
            overlap=nms_overlap,  # IoU threshold for suppression
            threshold=test_threshold  # Confidence threshold
        )

        # Convert offsets to absolute coordinates for saving
        p_x = boxs_default[:, 0]
        p_y = boxs_default[:, 1]
        p_w = boxs_default[:, 2]
        p_h = boxs_default[:, 3]

        tx = pred_box_nms[:, 0]
        ty = pred_box_nms[:, 1]
        tw = pred_box_nms[:, 2]
        th = pred_box_nms[:, 3]

        abs_x = p_x + tx * p_w
        abs_y = p_y + ty * p_h
        abs_w = p_w * np.exp(tw)
        abs_h = p_h * np.exp(th)

        pred_box_abs = np.stack([
            abs_x - abs_w / 2, abs_y - abs_h / 2,
            abs_x + abs_w / 2, abs_y + abs_h / 2
        ], axis=1)
        pred_box_abs = np.clip(pred_box_abs, 0.0, 1.0)

        # TODO: save predicted bounding boxes and classes to a txt file.
        # you will need to submit those files for grading this assignment
        # save predictions
        save_dir = "/Users/sukanya/Downloads/materials/test_predictions"
        os.makedirs(save_dir, exist_ok=True)
        txt_file = os.path.join(save_dir, dataset_test.img_names[i].rsplit('.', 1)[0] + ".txt")
        with open(txt_file, 'w') as f:
            for box_abs, confidence in zip(pred_box_abs, pred_confidence_nms):
                class_id = np.argmax(confidence)
                if class_id < class_num - 1:  # Exclude background
                    conf_score = confidence[class_id]
                    if conf_score > test_threshold:  # Only save confident predictions
                        x_min, y_min, x_max, y_max = box_abs
                        f.write(f"{class_id} {conf_score:.4f} {x_min:.4f} {y_min:.4f} {x_max:.4f} {y_max:.4f}\n")

        print(f"DEBUG: Boxes after NMS with conf > 0.5:")
        count = np.sum(pred_confidence_nms > 0.5)
        print(f"Total boxes: {count}")

        # Visualize (no ground truth available for test set)
        # pred_box_nms is in offset format, which is what visualize_pred expects
        visualize_pred("test", pred_confidence_nms, pred_box_nms, None, None, images_[0].numpy(), boxs_default)
        cv2.waitKey(500)
