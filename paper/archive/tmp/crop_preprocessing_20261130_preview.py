from pathlib import Path
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, 'F:/geoguessr')
from geobaseline.io import load_prepared
from geobaseline.preprocessing import mask_interface
from geofusion.streetclip_clahe import processed_tiles
from geofusion.streetclip_views import overlapping_tiles

root = Path('F:/geoguessr')
_, rows, _, _ = load_prepared(root/'artifacts/streetclip_visual_split_20261110')
chosen = [next(r for r in rows if r['split']=='val' and r['label']==label)
          for label in ('Japan','Vietnam','France')]
panel = Image.new('RGB',(1344,1080),'white')
draw = ImageDraw.Draw(panel)
for block,row in enumerate(chosen):
    image = Image.open(root/'compressed_dataset'/row['relative_path']).convert('RGB')
    original, enhanced = overlapping_tiles(mask_interface(image)), processed_tiles(image)
    y = block*360
    draw.text((10,y+4),row['label']+' validation / original E2 crops',fill='black')
    draw.text((10,y+180),'Lab-L CLAHE / clip 2, blend 0.5',fill='black')
    for j in range(4):
        for tiles,offset in ((original,24),(enhanced,200)):
            tile = tiles[j].copy()
            tile.thumbnail((330,150),Image.Resampling.LANCZOS)
            panel.paste(tile,(j*336,y+offset))
path = root/'tmp/crop_preprocessing_20261130_preview.png'
panel.save(path)
print(path)
