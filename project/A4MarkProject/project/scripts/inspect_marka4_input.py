"""Read-only input and ChArUco diamond audit; no camera assumptions."""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')

from pathlib import Path
import hashlib
import json
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps, ExifTags, ImageDraw


def main():
    source = Path(sys.argv[1])
    output = Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    contact = Image.new('RGB', (1200, 850), '#eeeeee')
    draw = ImageDraw.Draw(contact)
    records = {}
    for index, view in enumerate(('top', 'medial', 'lateral')):
        path = source / (view + '.jpg')
        im = Image.open(path)
        exif = im.getexif()
        metadata = {ExifTags.TAGS.get(k, str(k)): str(v) for k,v in exif.items()}
        try:
            metadata.update({ExifTags.TAGS.get(k, str(k)): str(v) for k,v in exif.get_ifd(34665).items()})
        except Exception:
            pass
        rgb = ImageOps.exif_transpose(im).convert('RGB')
        gray = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2GRAY)
        dictionaries = []
        best = None
        # A match must be measured; enumerate the predefined family rather than invent it.
        for name in ('DICT_4X4_50','DICT_4X4_100','DICT_4X4_250','DICT_4X4_1000',
                     'DICT_5X5_50','DICT_5X5_100','DICT_5X5_250','DICT_5X5_1000',
                     'DICT_6X6_50','DICT_6X6_100','DICT_6X6_250','DICT_6X6_1000',
                     'DICT_7X7_50','DICT_7X7_100','DICT_7X7_250','DICT_7X7_1000',
                     'DICT_ARUCO_ORIGINAL'):
            dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco,name))
            params = cv2.aruco.DetectorParameters()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
            corners, ids, rejected = cv2.aruco.ArucoDetector(dictionary,params).detectMarkers(gray)
            if ids is not None:
                item = dict(dictionary=name, ids=ids.ravel().tolist(),
                            corners=[x.reshape(4,2).tolist() for x in corners])
                dictionaries.append(item)
                if best is None or len(ids) > len(best['ids']):
                    best = item
        annotated = np.array(rgb)[:,:,::-1].copy()
        if best:
            cv2.aruco.drawDetectedMarkers(annotated,
                [np.array(x,dtype=np.float32).reshape(1,4,2) for x in best['corners']],
                np.array(best['ids'],dtype=np.int32).reshape(-1,1))
        preview = Image.fromarray(annotated[:,:,::-1])
        preview.thumbnail((398,800))
        contact.paste(preview,(index*400,30))
        draw.text((index*400+10,10),view,fill='black')
        cv2.imwrite(str(output/(view+'_markers.jpg')),annotated)
        records[view] = dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             size_wh=rgb.size,metadata=metadata,dictionary_matches=dictionaries)
        print(view, rgb.size, metadata, [(x['dictionary'],len(x['ids']),x['ids']) for x in dictionaries],flush=True)
    contact.save(output/'source_contact.png')
    (output/'source_manifest.json').write_text(json.dumps(records,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
