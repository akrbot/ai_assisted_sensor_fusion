"""Print position / heading RMSE per filter for trajectory CSVs (quick look)."""
import glob, sys
import numpy as np, pandas as pd
for f in sorted(glob.glob(sys.argv[1])):
    d = pd.read_csv(f)
    names = sorted({c[:-2] for c in d.columns if c.endswith('_x') and not c.startswith('gt')})
    print(f.split('/')[-1].split('__custom')[0].split('__rl')[0])
    for k in names:
        e = np.hypot(d[k + '_x'] - d.gt_x, d[k + '_y'] - d.gt_y)
        h = np.degrees(np.abs(np.angle(np.exp(1j * (d[k + '_yaw'] - d.gt_yaw)))))
        print('   %-9s pos rmse %7.3f max %7.3f | yaw rmse %6.2f max %6.2f deg'
              % (k, np.sqrt(np.nanmean(e ** 2)), np.nanmax(e),
                 np.sqrt(np.nanmean(h ** 2)), np.nanmax(h)))
