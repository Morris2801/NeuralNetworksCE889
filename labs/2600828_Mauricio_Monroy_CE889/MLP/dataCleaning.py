'''
Title: dataCleaning.py
Function: based on rules, deletes certain game runs that might skew lander's behavior undesirably 
Contains: Script that groups rows by game, maps ending conditions, deletes unfavorable ones
'''

inputFile = r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\labs\2 game\Assignment Code\ce889_dataCollection.csv"
outputFile = r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\labs\2 game\Assignment Code\ce889_dataCollection_clean3.csv"

# Cleaning params
max_landing_speed = 7 #pixels per frame (a bit arbitrary, could force a softer landing with values 5-6)
nearPad_Y = 150 # Considers +-68ixels as y0 
next_game_change_crit = 20 #Pixels gap

rows = []
with open(inputFile) as f: #File loading 
    for line in f: 
        x, y, vel_y, vel_x = line.strip().split(",")
        rows.append([float(x), float(y), float(vel_y), float(vel_x)])

games = []
currentGame = [rows[0]]
for i in range(1, len(rows)):
    #Basically, checks if row before is linked to some degree (next_game_change_crit) to the current one
    jumpX = abs(rows[i][0] - rows[i - 1][0])
    jumpY = abs(rows[i][1] - rows[i - 1][1])
    if jumpX > next_game_change_crit or jumpY > next_game_change_crit: #Difference big, hole in progression <-> new game
        games.append(currentGame)
        currentGame = []
    currentGame.append(rows[i]) # Progression flows evenly = same game still
games.append(currentGame)

def ending_filter(game): 
    x, y, vel_y, vel_x = game[-1] #last row of the game
    if y > 80: 
        return "air" #sometimes when i manually deleted rows after losing, i deleted game logs partially
    if not (-10 <= x <= 50): # aprox estimates based on some trial-and-error runs I did with prints, uneven because lander kept drifting left 
        return "missed"
    if vel_y > max_landing_speed:
        return "too fast"
    return "landed"

#For counting
results = {"landed": 0, 
           "too fast": 0, 
           "missed": 0, 
           "air": 0
           }

kept = [] #Pruned dataset
for game in games: 
    ending = ending_filter(game)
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
print("\nKept ", len(kept), "rows out of", len(rows), "aprox", (len(kept)/len(rows))*100, "%")