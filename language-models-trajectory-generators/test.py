stat="""
59(yes), 67(yes), 63(no), 55(yes), 54(no), 60(no), 90(no),65(yes),45(no),58(no)
"""

import re
import numpy as np

# Extract numbers using regex
numbers = list(map(int, re.findall(r'\d+', stat)))

# Compute mean and variance
mean = np.mean(numbers)
var = np.var(numbers)

print(f"Mean: {mean}")
print(f"Variance: {var}")