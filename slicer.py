import os
from PIL import Image

def slice_image(image_path, output_folder, tile_size=(64, 64)):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    try:
        img = Image.open(image_path)
    except FileNotFoundError:
        print(f"Error")
        return

    img_width, img_height = img.size
    tile_w, tile_h = tile_size

    count = 0
    
    for y in range(0, img_height, tile_h):
        for x in range(0, img_width, tile_w):
            
            box = (x, y, x + tile_w, y + tile_h)
            
            tile = img.crop(box)

            if tile.size != tile_size: continue
            
            tile_filename = f"tile_{y}_{x}.png"
            tile_path = os.path.join(output_folder, tile_filename)
            tile.save(tile_path)
            count += 1


    print(f"Saved {count}")

#slice_image('C:\\University\\4_course\\1_semester\\ML\\Lab5\\DS_Lab4_00\\DS_Lab4\\map.jpg', 'Lab4\\data\\classes\\DS_Lab4\\ANTHROPOGENIC')