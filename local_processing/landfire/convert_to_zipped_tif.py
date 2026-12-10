import os
import argparse
import tempfile
import zipfile
import rasterio
from rasterio.windows import Window

def convert_to_zipped_tif(input_zip, internal_path, output_zip):
    print(f"Starting conversion for: {input_zip}")
    
    base_name = os.path.basename(output_zip).replace('.zip', '.tif')
    
    with tempfile.TemporaryDirectory() as temp_dir:
        print(f"  -> Extracting {input_zip} to temporary space...")
        with zipfile.ZipFile(input_zip, 'r') as zf:
            zf.extractall(temp_dir)
        
        esri_grid_dir = os.path.join(temp_dir, internal_path)
        temp_tif_path = os.path.join(temp_dir, base_name)
        
        print(f"  -> Reading metadata from ESRI Grid: {esri_grid_dir}")
        with rasterio.open(esri_grid_dir) as src:
            profile = src.profile
            profile.update(
                driver="GTiff",
                compress="lzw",    
                tiled=True,
                blockxsize=256,
                blockysize=256
            )
            
            print(f"  -> Streaming to GeoTIFF: {temp_tif_path}")
            with rasterio.open(temp_tif_path, "w", **profile) as dst:
                chunk_size = 4096 
                
                for row_off in range(0, src.height, chunk_size):
                    for col_off in range(0, src.width, chunk_size):
                        w = min(chunk_size, src.width - col_off)
                        h = min(chunk_size, src.height - row_off)
                        
                        window = Window(col_off, row_off, w, h)
                        
                        block_data = src.read(1, window=window)
                        dst.write(block_data, 1, window=window)
                    
        print(f"  -> Zipping temporary TIF into: {output_zip}")
        with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_STORED) as zf_out:
            zf_out.write(temp_tif_path, arcname=base_name)
            
    print(f"Successfully finished: {output_zip}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert legacy zipped ESRI Grids to Zipped GeoTIFFs")
    parser.add_argument("--input-zip", required=True, help="Path to the .zip archive on disk")
    parser.add_argument("--internal-path", required=True, help="Folder path inside the zip to the grid")
    parser.add_argument("--output-zip", required=True, help="Path to save the final .zip file")
    
    args = parser.parse_args()
    convert_to_zipped_tif(args.input_zip, args.internal_path, args.output_zip)
