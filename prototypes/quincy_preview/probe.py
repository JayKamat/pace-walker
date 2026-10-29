import rasterio, numpy as np, sys, os
os.environ.setdefault('GDAL_HTTP_MERGE_CONSECUTIVE_RANGES','YES')
url = '/vsicurl/https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/MA_CentralEastern_2021_B21/TIFF/' + sys.argv[1]
with rasterio.open(url) as src:
    print(src.profile)
    print(src.bounds, src.overviews(1))
    e, n, half = float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    win = rasterio.windows.from_bounds(e-half, n-half, e+half, n+half, src.transform)
    a = src.read(1, window=win)
    print(a.shape, np.nanmin(a), np.nanmax(a))
    np.save(sys.argv[5], a)
