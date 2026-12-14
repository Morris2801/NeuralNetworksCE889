inputFile = r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\labs\2 game\Assignment Code\ce889_dataCollection.csv"
outputFile = r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\labs\2 game\Assignment Code\ce889_dataCollection_clean2.csv"

maxLandingSpeed = 7
nearPad_Y = 200

rows = []
with open(inputFile) as f: 
    for line in f: 
        x, y, vel_y, vel_x = line.strip().split(",")
        rows.append([float(x), float(y), float(vel_y), float(vel_x)])

games = []
currentGame = [rows[0]]
for i in range(1, len(rows)): 
    jumpX = abs(rows[i][0] - rows[i - 1][0])
    jumpY = abs(rows[i][1] - rows[i - 1][1])
    if jumpX > 20 or jumpY > 20: 
        games.append(currentGame)
        currentGame = []
    currentGame.append(rows[i])
games.append(currentGame)

def endingFilter(game): 
    x, y, vel_y, vel_x = game[-1]
    if y > 80: 
        return "air"
    if not (-10 <= x <= 50): 
        return "missed"
    if vel_y > maxLandingSpeed: 
        return "too fast"
    return "landed"

results = {"landed": 0, 
           "too fast": 0, 
           "missed": 0, 
           "air": 0
           }

kept = []
for game in games: 
    ending = endingFilter(game)
    results[ending] +=1
    goodLanding = (ending =="landed")
    for x, y, vel_y, vel_x in game:
        if y>= nearPad_Y: 
            kept.append([x, y, vel_y, vel_x])
        elif goodLanding and vel_y >0: 
            kept.append([x,y,vel_y,vel_x])

with open(outputFile, "w") as f: 
    for x, y, vel_y, vel_x in kept:
        f.write(f"{x},{y},{vel_y},{vel_x}\n")
print("Games:", len(games))
for ending, count in results.items(): 
    print(f"  {ending:17s} {count:5d}  ({100 * count / len(games):.1f}%)")
print("\nKept ", len(kept), "rows out of", len(rows), "~", (len(kept)/len(rows))*100, "%")