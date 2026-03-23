import argparse
import torch
from torchvision.io.image import decode_image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.utils import draw_bounding_boxes
from torchvision.transforms.functional import to_pil_image

def bounding_box(img: str):
    img = decode_image(img)
    # im = to_pil_image(img)
    # im.show()

    # Initialize pretrained model
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=0.9)
    model.eval()

    # Initialize the inference transforms
    preprocess = weights.transforms()

    # Apply inference preprocessing transforms
    batch = [preprocess(img)]

    # Predict bounding box, label
    prediction = model(batch)[0]
    labels = [weights.meta["categories"][i] for i in prediction["labels"]]
    
    # print(prediction)
    # print(labels)
    bb = None

    for i in range(0, len(prediction["labels"])):
        print(i)
        if prediction["labels"][i] == 18: # 18 => dog
            bb = prediction["boxes"][i]
            break

    # Save results
    return bb.detach()

def square_bounding_box(img: str, bb: torch.Tensor):
    # row = [path[i], x_width[i], y_height[i], xmin[i], xmax[i], ymin[i], ymax[i]]
    # bb: (x_min, y_min, x_max, y_max)
    img = decode_image(img)
    x_width = img.shape[2]
    y_height = img.shape[1]
    x_min = int(bb[0])
    x_max = int(bb[2])
    y_min = int(bb[1])
    y_max = int(bb[3])

    d_space = y_min
    u_space = y_height - y_max
    l_space = x_min
    r_space = x_width - x_max
    y_len = y_max - y_min
    x_len = x_max - x_min

    if y_len < x_len:
        diff = x_len - y_len
        diff_side = diff // 2
        if (u_space < diff_side and d_space < diff_side) or x_len > y_height:
            #increase y
            y_min = 0
            y_max = y_height
            diff = x_len - y_height
            diff_side = diff // 2
            # reduce x bounds  
            x_min += diff_side
            x_max -= diff_side
        elif u_space < diff_side:
            # increase ymin bound more
            y_max = y_height
            y_min = y_max - x_len
        elif d_space < diff_side:
            # increase ymax bound more
            y_min = 0
            y_max = x_len
        else:
            # increase y bounds equally
            y_min -= diff_side
            y_max += diff_side
    elif y_len > x_len:
        diff = y_len - x_len
        diff_side = diff // 2
        if (r_space < diff_side and l_space < diff_side) or y_len > x_width:
            # increase x 
            x_min = 0
            x_max = x_width
            diff = y_len - x_width
            diff_side = diff // 2
            # reduce y bounds
            y_min += diff_side
            y_max -= diff_side
        elif l_space < diff_side:
            # increase xmin bound more
            x_max = x_width
            x_min = x_max - y_len
        elif r_space < diff_side:
            # increase xmax bound more
            x_min = 0
            x_max = y_len
        else:
            # increase y bounds equally
            x_min -= diff_side
            x_max += diff_side
    # check bounds are valid
    if x_min < 0:
        # print(i)
        # print(row[1:])
        # print([x_min, x_max, y_min, y_max])
        raise Exception("Invalid xmin")
    if y_min < 0:
        # print(i)
        # print(row[1:])
        # print([x_min, x_max, y_min, y_max])
        raise Exception("Invalid ymin")
    if x_max > x_width:
        error = x_max - x_width
        x_max -= error
        y_max -= error
        if x_max > x_width:
            # print(i)
            # print(row[1:])
            # print([x_min, x_max, y_min, y_max])
            raise Exception("Invalid xmax")
    if y_max > y_height:
        # print(i)
        # print(row[1:])
        # print([x_min, x_max, y_min, y_max])
        raise Exception("Invalid ymax")

    # account for integer rounding issues...
    if (x_max - x_min) > (y_max - y_min):
        x_max -= 1
    elif (x_max - x_min) < (y_max - y_min):
        y_max -= 1
    # check bounds are square
    if (x_max - x_min) != (y_max - y_min):
        raise Exception("still not square")
    
    return [x_min, x_max, y_min, y_max]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img", type=str)

    # pass all arguments to image_search
    bounding_box(**vars(parser.parse_args()))