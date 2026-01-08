import numpy as np
import cv2
from matplotlib import pyplot as plt
from tensorflow.python.ops.metrics_impl import true_negatives_at_thresholds

from dataset_copy import iou, iou_non_max_supp

colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
#use [blue green red] to represent different classes

# Class names for labeling
class_names = {0: 'cat', 1: 'dog', 2: 'person'}


def visualize_pred(windowname, pred_confidence, pred_box, ann_confidence, ann_box, image_, boxs_default):
    # input:
    # windowname      -- the name of the window to display the images
    # pred_confidence -- the predicted class labels from SSD, [num_of_boxes, num_of_classes]
    # pred_box        -- the predicted bounding boxes from SSD, [num_of_boxes, 4]
    # ann_confidence  -- the ground truth class labels, [num_of_boxes, num_of_classes]
    # ann_box         -- the ground truth bounding boxes, [num_of_boxes, 4]
    # image_          -- the input image to the network
    # boxs_default    -- default bounding boxes, [num_of_boxes, 8]

    _, class_num = pred_confidence.shape
    # class_num = 4
    class_num = class_num - 1
    # class_num = 3 now, because we do not need the last class (background)

    skip_ground_truth = False

    if ann_confidence is None or ann_box is None:
        print("Test mode, no ground truth provided")
        skip_ground_truth = True

    # convert from [C,H,W] to [H,W,C]
    image = np.transpose(image_, (1, 2, 0))
    image = (image * 255).astype(np.uint8)

    # create images for visualization
    if skip_ground_truth:
        # for test mode: separate predicted boxes and default boxes
        image_pred_boxes = np.zeros(image.shape, np.uint8)
        image_pred_default = np.zeros(image.shape, np.uint8)
        image_pred_boxes[:] = image[:]
        image_pred_default[:] = image[:]
    else:
        # for training/validation: ground truth and predictions
        image_gt = np.zeros(image.shape, np.uint8)
        image_pred = np.zeros(image.shape, np.uint8)
        image_gt[:] = image[:]
        image_pred[:] = image[:]

    img_height = image.shape[0]
    img_width = image.shape[1]

    # skip ground truth = true during testing

    if not skip_ground_truth:
        # draw ground truth
        for i in range(len(ann_confidence)):
            for j in range(class_num):
                if ann_confidence[
                    i, j] > 0.7:  # if the network/ground_truth has high confidence on cell[i] with class[j]
                    # TODO:
                    # image1: draw ground truth bounding boxes on image1
                    # image2: draw ground truth "default" boxes on image2 (to show that you have assigned the object to the correct cell/cells)

                    # you can use cv2.rectangle as follows:
                    # start_point = (x1, y1) #top left corner, x1<x2, y1<y2
                    # end_point = (x2, y2) #bottom right corner
                    # color = colors[j] #use red green blue to represent different classes
                    # thickness = 2
                    # cv2.rectangle(image?, start_point, end_point, color, thickness)

                    # get box center width height
                    p_x, p_y, p_w, p_h = boxs_default[i, 0:4]
                    # get relative offsets
                    tx, ty, tw, th = ann_box[i]
                    # color = colors[j] #use red green blue to represent different classes
                    # thickness = 2
                    thickness = 2

                    # get the absolute box coordinates - ground truth bb center height width
                    ground_x = p_x + tx * p_w
                    ground_y = p_y + ty * p_h
                    ground_w = p_w * np.exp(tw)
                    ground_h = p_h * np.exp(th)

                    # ------ draw ground truth bounding boxes in BLUE -------- #

                    # calculate the min/max x and y
                    # convert norm coords to pixel coords
                    x_min = max(0, int((ground_x - ground_w / 2) * img_width))  # # top left corner x
                    x_max = min(img_width, int((ground_x + ground_w / 2) * img_width))  # # bottom right corner x
                    y_min = max(0, int((ground_y - ground_h / 2) * img_height))  # # top left corner y
                    y_max = min(img_height, int((ground_y + ground_h / 2) * img_height))  # bottom right corner y

                    # visualise: draw ground truth bounding boxes in BLUE
                    cv2.rectangle(image_gt, (x_min, y_min), (x_max, y_max), (255, 0, 0), thickness)

                    # Add class label text for ground truth
                    label_text = f"{class_names[j]}"
                    cv2.putText(image_gt, label_text, (x_min, max(15, y_min - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

                    # -----  draw ground truth "default" boxes in RED (to show that you have assigned the object to the correct cell/cells) ----- #
                    # dafault box = [x_center, y_center, box_width, box_height, x_min, y_min, x_max, y_max]
                    xmin, ymin, xmax, ymax = boxs_default[i, 4], boxs_default[i, 5], boxs_default[i, 6], boxs_default[
                        i, 7]

                    default_x_min = int(xmin * img_width)
                    default_x_max = int(xmax * img_width)
                    default_y_min = int(ymin * img_height)
                    default_y_max = int(ymax * img_height)

                    cv2.rectangle(image_gt, (default_x_min, default_y_min), (default_x_max, default_y_max), (0, 0, 255),
                                  thickness)

    # pred
    for i in range(len(pred_confidence)):
        for j in range(class_num):
            if pred_confidence[i, j] > 0.7:
                # TODO:
                # image3: draw network-predicted bounding boxes on image3
                # image4: draw network-predicted "default" boxes on image4 (to show which cell does your network think that contains an object)
                # get box center width height
                pred_x, pred_y, pred_w, pred_h = boxs_default[i, 0:4]
                # get predicted offsets
                tx, ty, tw, th = pred_box[i]
                # color = colors[j] #use red green blue to represent different classes
                # thickness = 2
                thickness = 2

                # get the absolute box coordinates from model - prediction bb center height width
                prediction_x = pred_x + tx * pred_w
                prediction_y = pred_y + ty * pred_h
                prediction_w = pred_w * np.exp(tw)
                prediction_h = pred_h * np.exp(th)

                # convert norm coords to pixel coords
                x_min = max(0, int((prediction_x - prediction_w / 2) * img_width))
                x_max = min(img_width, int((prediction_x + prediction_w / 2) * img_width))
                y_min = max(0, int((prediction_y - prediction_h / 2) * img_height))
                y_max = min(img_height, int((prediction_y + prediction_h / 2) * img_height))
                print("From visuallization: xmin, ymin, xmax, ymax", x_min, y_min, x_max, y_max)

                # -------------- draw network-predicted bounding boxes in red ------------- #
                # visualise - draw network-predicted bounding boxes in red
                if skip_ground_truth:
                    # test mode: draw predicted boxes separately
                    cv2.rectangle(image_pred_boxes, (x_min, y_min), (x_max, y_max), (0, 0, 255), thickness)
                    # Add class label text with confidence score for predictions
                    label_text = f"{class_names[j]} {pred_confidence[i, j]:.2f}"
                    cv2.putText(image_pred_boxes, label_text, (x_min, max(15, y_min - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (0, 0, 255), 1)
                else:
                    # training/validation mode: draw on combined image
                    cv2.rectangle(image_pred, (x_min, y_min), (x_max, y_max), (0, 0, 255), thickness)
                    # Add class label text for predictions
                    label_text = f"{class_names[j]}"
                    cv2.putText(image_pred, label_text, (x_min, max(15, y_min - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255),
                                1)

                # -------------- draw network-predicted default boxes in blue ------------- #
                # dafault box = [x_center, y_center, box_width, box_height, x_min, y_min, x_max, y_max]
                xmin, ymin, xmax, ymax = boxs_default[i, 4], boxs_default[i, 5], boxs_default[i, 6], boxs_default[i, 7]
                default_x_min = int(xmin * img_width)
                default_x_max = int(xmax * img_width)
                default_y_min = int(ymin * img_height)
                default_y_max = int(ymax * img_height)

                # visualise - draw network-predicted "default" boxes in BLUE
                if skip_ground_truth:
                    # # Test mode: draw default boxes separately
                    # cv2.rectangle(image_pred_default, (default_x_min, default_y_min), (default_x_max, default_y_max),
                    #               (255, 0, 0),
                    #               thickness)
                    # label_text = f"{class_names[j]}"
                    # cv2.putText(image_pred_default, label_text, (default_x_min, max(15, default_y_min - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0),
                    #             1)
                    pass
                else:
                    # Training/validation mode: draw on combined image
                    cv2.rectangle(image_pred, (default_x_min, default_y_min), (default_x_max, default_y_max),
                                  (255, 0, 0),
                                  thickness)
                    label_text = f"{class_names[j]}"
                    cv2.putText(image_pred, label_text, (default_x_min, max(15, default_y_min - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (255, 0, 0),
                                1)

    # combine images side by side
    if skip_ground_truth:
        # # test mode: show predicted boxes (red) and default boxes (blue) side by side
        # h, w, _ = image_pred_boxes.shape
        # combined_image = np.zeros([h, w * 2, 3], np.uint8)
        # combined_image[:, :w] = image_pred_boxes  # left: predicted bounding boxes (red)
        # combined_image[:, w:] = image_pred_default  # right: predicted default boxes (blue)
        # display_text = " [Pred boxes (red) | Pred default (blue)]"
        # test mode: show only predicted boxes (red)
        combined_image = image_pred_boxes  # only predicted bounding boxes (red)
        display_text = " [Pred boxes (red)]"
    else:
        # training/validation mode: show ground truth and predictions side by side
        h, w, _ = image_gt.shape
        combined_image = np.zeros([h, w * 2, 3], np.uint8)
        combined_image[:, :w] = image_gt  # left: ground truth (blue boxes + red default)
        combined_image[:, w:] = image_pred  # right: predicted (red boxes + blue default)
        display_text = " [GT (blue default) | Pred (red default)]"

    cv2.imshow(windowname + display_text, combined_image)
    cv2.waitKey(1)
    # if you are using a server, you may not be able to display the image.
    # in that case, please save the image using cv2.imwrite and check the saved image for visualization.

def non_maximum_suppression(confidence_, box_, boxs_default, overlap=0.5, threshold=0.5):
    #TODO: non maximum suppression
    #input:
    #confidence_  -- the predicted class labels from SSD, [num_of_boxes, num_of_classes]
    #box_         -- the predicted bounding boxes from SSD, [num_of_boxes, 4]
    #boxs_default -- default bounding boxes, [num_of_boxes, 8]
    #overlap      -- if two bounding boxes in the same class have iou > overlap, then one of the boxes must be suppressed
    #threshold    -- if one class in one cell has confidence > threshold, then consider this cell carrying a bounding box with this class.

    #output:
    #depends on your implementation.
    #if you wish to reuse the visualize_pred function above, you need to return a "suppressed" version of confidence [5,5, num_of_classes].
    #you can also directly return the final bounding boxes and classes, and write a new visualization function for that.

    # original box offsets
    box_offsets_original = box_.copy()

    # apply transformation to convert from offsets [tx, ty, tw, th] rel to def boxes into absolute coordinates [xmin, ymin, xmax, ymax]

    # extract default box params
    p_x = boxs_default[:, 0]  # center x
    p_y = boxs_default[:, 1]  # center y
    p_w = boxs_default[:, 2]  # width
    p_h = boxs_default[:, 3]  # height

    # extract offsets
    tx = box_[:, 0]
    ty = box_[:, 1]
    tw = box_[:, 2]
    th = box_[:, 3]

    # convert offsets to absolute coordinates
    abs_x = p_x + tx * p_w
    abs_y = p_y + ty * p_h
    abs_w = p_w * np.exp(tw)
    abs_h = p_h * np.exp(th)

    # convert to [x_min, y_min, x_max, y_max]
    x_min = abs_x - abs_w / 2
    y_min = abs_y - abs_h / 2
    x_max = abs_x + abs_w / 2
    y_max = abs_y + abs_h / 2

    # decode offsets into absolute box coordinates for NMS
    box_absolute = np.stack([x_min, y_min, x_max, y_max], axis=1)

    # get the num boxes, num class from confidence_ [num_of_boxes, num_of_classes]
    num_boxes = confidence_.shape[0]
    num_classes = confidence_.shape[1]

    # create empty arrays to store outputs - later fill them up
    max_suppressed_confidence_ = np.zeros([num_boxes, num_classes], np.float32)
    max_suppressed_box_ = np.zeros([num_boxes, 4], np.float32)

    # iterate through each class
    # skip last one which is background num_classes - 1
    for class_num in range(num_classes - 1):
        # prepare lists A and B
        # Keep two lists: A = all predicted bounding boxes; B = [ ]
        A_index = list(range(num_boxes)) # indices of all boxes
        B_index = [] # indices of kept boxes that pass

        while len(A_index) > 0:
            # 1. Select the bounding box in A with the highest probability in class cat, dog or person (this class)
            class_score = confidence_[A_index, class_num]
            max_score_index = np.argmax(class_score)
            best_bb_box_index = A_index[max_score_index] # og index in full list
            best_bb_box_score = class_score[max_score_index]

            # 2. If that highest probability is greater than a threshold (threshold=0.5), proceed; otherwise,
            # the NMS is done
            if best_bb_box_score <= threshold: # if highest probability is less eq threshold, NMS is done
                break

            # 3. Denote the bounding box with the highest probability as x. Move x from A to B
            x = best_bb_box_index
            B_index.append(x)
            A_index.remove(x)

            # 4. For all boxes in A, if a box has IOU greater than an overlap threshold (overlap=0.5) with x,
            # remove that box from A.

            # get list of box indices to be removed
            remove_boxes = [] # list of boxes to remove with a lot of overlap with x
            for i in A_index:
                iou_calc = iou_non_max_supp(box_absolute[x], box_absolute[i]) # calculate iou for best box (x) and all boxes in A
                # ADD THIS DEBUG
                if iou_calc > 0.3:  # Only print significant overlaps
                    print(f"  IoU between box {x} and box {i}: {iou_calc:.3f}, overlap threshold: {overlap}")
                if iou_calc > overlap: # overlap > 0.5
                    remove_boxes.append(i) # add to list of boxes to be removed

            # remove the boxes with indices in remove_boxes from A
            A_index = [i for i in A_index if i not in remove_boxes]

            # 5. Jump to 1
            # continue loop

        # all box index appearing in B_index are to be kept
        for j in B_index:
            # for class class_num, keep the same confidence value only for boxes we did not suppress
            max_suppressed_confidence_[j, class_num] = confidence_[j, class_num]
            # store the org offsets, not absolute coordinates
            max_suppressed_box_[j] = box_offsets_original[j]

    return max_suppressed_confidence_, max_suppressed_box_

def generate_mAP(prediction_confidence, prediction_box, ann_confidence, ann_box, islast_epoch=False, iou_threshold=0.5):
    threshold_confidence = 0.5
    num_classes = prediction_confidence.shape[1]
    average_precisions = []
    pr_curves = []

    for class_num in range(num_classes - 1):  # exclude background
        # ------------------- select boxes for this class ------------------- #
        pred_mask = prediction_confidence[:, class_num] > threshold_confidence
        pred_boxes_class = prediction_box[pred_mask]
        pred_scores_class = prediction_confidence[pred_mask, class_num]

        true_mask = ann_confidence[:, class_num] > threshold_confidence
        true_boxes_class = ann_box[true_mask]

        # ------------------- sort predictions by confidence ------------------- #
        sort_idx = np.argsort(-pred_scores_class)
        pred_boxes_class = pred_boxes_class[sort_idx]
        pred_scores_class = pred_scores_class[sort_idx]

        # ------------------- match predictions to ground truth ------------------- #
        tp = np.zeros(len(pred_boxes_class))
        fp = np.zeros(len(pred_boxes_class))
        matched_gt_indices = set()

        for i, box in enumerate(pred_boxes_class):
            if len(true_boxes_class) == 0:
                fp[i] = 1
                continue

            # VECTORIZED IOU CALCULATION - Much faster!
            # box: [x_min, y_min, x_max, y_max]
            # true_boxes_class: [N, 4] where each row is [x_min, y_min, x_max, y_max]

            # Calculate intersection
            x_min_inter = np.maximum(box[0], true_boxes_class[:, 0])
            y_min_inter = np.maximum(box[1], true_boxes_class[:, 1])
            x_max_inter = np.minimum(box[2], true_boxes_class[:, 2])
            y_max_inter = np.minimum(box[3], true_boxes_class[:, 3])

            inter_w = np.maximum(0, x_max_inter - x_min_inter)
            inter_h = np.maximum(0, y_max_inter - y_min_inter)
            intersection = inter_w * inter_h

            # Calculate areas
            box_area = (box[2] - box[0]) * (box[3] - box[1])
            gt_areas = (true_boxes_class[:, 2] - true_boxes_class[:, 0]) * \
                       (true_boxes_class[:, 3] - true_boxes_class[:, 1])

            # Calculate union and IOU
            union = box_area + gt_areas - intersection
            ious = intersection / np.maximum(union, 1e-8)

            best_iou_idx = np.argmax(ious)
            best_iou = ious[best_iou_idx]

            if best_iou >= iou_threshold and best_iou_idx not in matched_gt_indices:
                tp[i] = 1
                matched_gt_indices.add(best_iou_idx)
            else:
                fp[i] = 1

        # ------------------- compute precision and recall ------------------- #
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        precision = tp_cumsum / np.maximum(tp_cumsum + fp_cumsum, 1e-8)
        recall = tp_cumsum / max(len(true_boxes_class), 1)

        pr_curves.append((recall, precision, class_num))

        # ------------------- compute AP using 11-point interpolation ------------------- #
        recall_levels = np.linspace(0, 1, 11)
        precisions_at_recall_levels = []
        for recall_level in recall_levels:
            precisions = precision[recall >= recall_level] if np.any(recall >= recall_level) else [0]
            precisions_at_recall_levels.append(max(precisions))
        ap = np.mean(precisions_at_recall_levels)
        average_precisions.append(ap)

    # ------------------- plot all PR curves together ------------------- #
    if islast_epoch:
        plt.figure(figsize=(8, 6))
        for recall, precision, class_num in pr_curves:
            plt.plot(recall, precision, marker='o', label=f'Class {class_num}')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves')
        plt.grid(True)
        plt.legend()


        # SAVE PLOT (no automatic window popup)
        save_path = "/Users/sukanya/Downloads/materials/mAP_plot.png"
        plt.savefig(save_path, dpi=300)
        plt.close()

        print(f"mAP plot saved to: {save_path}")

        plt.show() # saved before show

    mAP = np.mean(average_precisions)

    return mAP

def generate_mAP_old(prediction_confidence, prediction_box, ann_confidence, ann_box, iou_threshold=0.5):
    #TODO: Generate mAP

    threshold_confidence = 0.5

    # prediction_confidence = [num_of_boxes, num_of_classes]
    num_boxes = prediction_confidence.shape[0]
    num_classes = prediction_confidence.shape[1]

    # create blank list to store average precision for each class
    average_precision = []

    # epsilon to avoid division by 0
    eps = 1e-8

    # iterate through each class
    # skip last one which is background num_classes - 1
    for class_num in range(num_classes - 1):
        # confidence score per prediction
        confidence_scores = []
        # list of true positives
        tp = []
        # list of false positives
        fp = []
        # start iteration over all images in validation set
        for image_index in range(len(prediction_confidence)):
            # Prediction
            mask_prediction = prediction_confidence[:, class_num] > threshold_confidence
            # predicted class score for this image
            predicted_class_score = prediction_confidence[mask_prediction, class_num]
            # predicted box for this image
            predicted_class_box = prediction_box[mask_prediction]
            # # ground truth label for this image
            # ann_label = ann_confidence[image_index]
            # # ground truth boxes for this image
            # ann_box_img = ann_box[image_index]

            # Ground truth
            mask_ann = ann_confidence[:, class_num] > threshold_confidence
            # predicted class score for this image
            ann_class_score = ann_confidence[mask_ann, class_num]
            # predicted box for this image
            ann_class_box = ann_box[mask_ann]
            # # ground truth label for this image
            # ann_label = ann_confidence[image_index]
            # # ground truth boxes for this image
            # ann_box_img = ann_box[image_index]

            # # ----------------- Predicate boxes for this class ----------------- #
            # # filter preds with confidence > threshold confidence
            # filter_predicted_box = predicted_class_score[:, class_num] > threshold_confidence
            # # predicted scores for this class
            # predicted_score = predicted_class_score[filter_predicted_box, class_num]
            # # predicted box for this class
            # predicted_box = predicted_class_box[filter_predicted_box]

            # ----------------- Sort and order ----------------- #
            # sort by decreasing confidence score - sort indices of predictions by score
            confidence_order = np.argsort(predicted_class_score)[::-1]
            # reorder boxes according to score
            predicted_class_box = predicted_class_box[confidence_order]
            # reorder scores
            predicted_class_score = predicted_class_score[confidence_order]

            # # select ground truth boxes for this class
            # ann_box_class_num = ann_label[:, class_num] > threshold_confidence
            # ann_class_box = ann_box_img[ann_box_class_num]
            # length_ann_class_box = len(ann_class_box)

            # # we have to keep track of which ground truth boxes are already matched to predictions
            # matched_ann_boxes = np.zeros(length_ann_class_box, dtype=bool)
            #
            # # -------------- Compare each predicted box with ground truth box ---------------- #
            # for predicted_box_iterate, confidence_score_iterate in zip(predicted_box, predicted_score):
            #     # save predicted score
            #     confidence_scores.append(confidence_score_iterate)

            tp = np.zeros(len(predicted_class_box))
            fp = np.zeros(len(predicted_class_box))
            matched_truth_index = set()

            for i, prediction_box_i in enumerate(predicted_class_box):
                if len(ann_class_box) ==0:
                    fp[i] = 1
                    continue
                # get ious
                ious_predicted = np.array([iou(prediction_box_i, ann) for ann in ann_class_box])
                # find max iou
                max_iou_predicted = np.max(ious_predicted)
                # find the ann box with max iou
                max_iou_index = np.argmax(ious_predicted)

                if max_iou_predicted >= iou_threshold and max_iou_index not in matched_truth_index:
                    # checking if max iou of predicted box exceeds threshold
                    tp[i] = 1
                    # we mark this ground truth box as matched with a predicted box
                    matched_truth_index.add(max_iou_index)
                else:
                    # case of false positive - either max iou < threshold or ground truth box already matched
                    fp[i] = 1

        # Convert tp, fp and confidence_scores to numpy for calcs
        # tp = np.array(tp)
        # fp = np.array(fp)
        # confidence_scores = np.array(confidence_scores)
        #
        # # check if confidence score is empty array, if so average precision = 0
        # if confidence_scores.size == 0:
        #     average_precision_per_class.append(np.nan)
        #     continue
        #
        # # else
        #
        # # sort all detections by decreasing order confidence
        # decreasing_order_confidence = np.argsort(confidence_scores)[::-1]
        # tp = tp[decreasing_order_confidence] # reorder tp according to score
        # fp = fp[decreasing_order_confidence] # reorder fp according to score
        #
        # compute cumulative true and false positives
        tp_cumulative = np.cumsum(tp) # cum sum = number of tps upto each detection
        fp_cumulative = np.cumsum(fp) # cum sum = number of fps upto each detection

        # get length of tp and fp cumulative
        length_tp_cumulative = len(tp_cumulative)
        length_fp_cumulative = len(fp_cumulative)

        # computing precision and recall
        # total_ann_boxes = np.sum([np.sum(a[:, class_num] > threshold_confidence) for a in ann_confidence]) + eps # total num of ann - ground truth boxes
        total_ann_boxes = max(len(ann_class_box), 1)
        precision = tp_cumulative / (tp_cumulative + fp_cumulative + eps) # precision = tp/(tp+fp)
        recall = tp_cumulative / total_ann_boxes # recall = tp/(total num of anns)

        # Calculating average precision using 11 point interpolation
        # create recall points from 0 to 1 - 0, 0.1, 0.2, ..., 1 (11 points)
        recall_points = np.linspace(0, 1, 11)
        precision_at_recall = []

        for recall_point in recall_points:
            # find all precision points where recall >= current recall point
            precisions_greater_recall = precision[recall >= recall_point]
            # no precision values meet the recall threshold
            if precisions_greater_recall.size == 0:
                precision_at_recall.append(0)
            else:
                # maximum precision value there are precision values that meet the recall threshold, take maximum one
                precision_at_recall.append(np.max(precisions_greater_recall))

        ap_curr_class = np.mean(precision_at_recall)
        average_precision.append(ap_curr_class)

    #     # calculate average precision = mean over 11 recall levels
    #     average_precision = np.mean(precision_at_recall)
    #     # store the avg precision score for current class
    #     average_precision_per_class.append(average_precision)
    #
    # compute the mean avg pres
    mAP = np.mean(average_precision)

    # # print
    # for curr_class, avg_precision in enumerate(average_precision_per_class):
    #     print(f"Class {curr_class}: AP = {avg_precision:.4f}")
    # print(f"mAP = {mAP:.4f}")
    #
    # # plot a precision-recall curve
    # plt.figure(figsize=(8, 6))
    # plt.plot(recall, precision, label=f"Class {class_num} (AP={mAP:.3f})")
    # plt.xlabel("Recall")
    # plt.ylabel("Precision")
    # plt.title("Precision-Recall Curves")
    # plt.legend()
    # plt.grid(True)
    # plt.tight_layout()
    # plt.show()

    return mAP






