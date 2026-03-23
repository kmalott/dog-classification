import os
import torch

from torchvision.io import write_jpeg
from torchvision.io.image import decode_image
from .bb import bounding_box, square_bounding_box

def preprocess(input_folder: str,
    output_folder: str
    ):
    img_files = os.listdir(input_folder)
    input_folder += '/'
    for file in img_files:
        file_name = os.path.join(input_folder, file)
        save_path = os.path.join()

        # get bounding box
        bb = bounding_box(file_name)

        # get square bounding box
        bb_sq = square_bounding_box(file_name, bb)
        x0, y0, x1, y1 = bb_sq
        print(bb, bb_sq)

        # interpolate image (rescale to desired size)
        img = decode_image(file_name)
        img = img[:, y0:y1, x0:x1]
        img = torch.nn.functional.interpolate(img, size=(128,128), mode='bicubic', align_corners=False, antialias=True).squeeze(0)

        # save img
        write_jpeg(img, save_path, quality=100)
        break


if __name__ == "__main__":
    preprocess("./rawdata/beagle")