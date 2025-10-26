import numpy as np
stat_res="""50
47
53
75
71
90
46
106
62
55"""
stat_res=stat_res.split("\n")
stat_res=[int(i) for i in stat_res]
print(np.mean(stat_res),np.var(stat_res))