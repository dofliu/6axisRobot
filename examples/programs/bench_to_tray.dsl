# 範例 1 的 DSL 版本：工作台取料點 (0.45, 0) → 料盤格 0 (0.405, -0.215)
# 每行一個指令；值為 JSON 或逗號分隔數字；# 之後為註解
move_j tcp=0.45,0,0.30
move_l tcp=0.45,0,0.125 speed=0.5
grip force=40
move_l tcp=0.45,0,0.25
move_j tcp=0.405,-0.215,0.25
move_l tcp=0.405,-0.215,0.129 speed=0.5
release
move_l tcp=0.405,-0.215,0.25
