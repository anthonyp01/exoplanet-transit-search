import warnings; warnings.filterwarnings("ignore")
from astroquery.vizier import Vizier
v = Vizier(columns=["**"], row_limit=5)
for cat in ["J/ApJ/804/64", "J/AJ/147/20", "J/ApJS/220/16", "J/AJ/145/52", "J/MNRAS/479/1332", "J/ApJ/748/93", "J/MNRAS/443/2561"]:
    try:
        r = v.get_catalogs(cat)
        for k in r.keys():
            t = r[k]
            print("=====", cat, k, len(t), list(t.colnames))
    except Exception as e:
        print("FAIL", cat, e)
