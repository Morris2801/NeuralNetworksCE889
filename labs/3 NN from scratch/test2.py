coordsInput = "248.94169727051644,426.79999999999995"

newList = coordsInput.split(',')
print(newList)
for i in range(2): 
    newList[i] = float(newList[i])

print(newList)