stat="""
31.79
3.51
2.89
16.31
8.1
15.27
2.1
3.12
7.47
3.25
"""

import re
import numpy as np

# Extract numbers using regex
numbers = list(map(int, re.findall(r'\d+', stat)))
numbers = np.array(numbers)
# Compute mean and variance
mean = np.mean(numbers)
var = np.var(numbers)

print(f"Mean: {mean}")
print(f"Variance: {var}")