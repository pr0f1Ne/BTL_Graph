import heapq

# Biến toàn cục lưu cache đường đi để tránh tính toán lại
PATH_CACHE = {}

def manhattan(r1, c1, r2, c2):
    return abs(r1 - r2) + abs(c1 - c2)

def get_neighbors(r, c, grid, N):
    """Lấy các ô lân cận hợp lệ (không ra ngoài viền, không đụng vật cản)."""
    directions = [('U', -1, 0), ('D', 1, 0), ('L', 0, -1), ('R', 0, 1)]
    neighbors = []
    for move, dr, dc in directions:
        nr, nc = r + dr, c + dc
        if 0 <= nr < N and 0 <= nc < N and grid[nr][nc] == 0:
            neighbors.append((move, nr, nc))
    return neighbors

def a_star(grid, start_r, start_c, goal_r, goal_c):
    """
    Thuật toán A* tìm đường đi ngắn nhất.
    Trả về danh sách các bước di chuyển, ví dụ: ['R', 'R', 'D', 'U']
    """
    N = len(grid)
    cache_key = (start_r, start_c, goal_r, goal_c)
    
    # Nếu đã có trong cache, trả về bản copy
    if cache_key in PATH_CACHE:
        return list(PATH_CACHE[cache_key])
        
    if (start_r, start_c) == (goal_r, goal_c):
        return []

    # Priority queue lưu (f_score, r, c, path)
    open_set = []
    heapq.heappush(open_set, (0, start_r, start_c, []))
    
    g_score = {(start_r, start_c): 0}
    
    while open_set:
        _, curr_r, curr_c, path = heapq.heappop(open_set)
        
        if (curr_r, curr_c) == (goal_r, goal_c):
            PATH_CACHE[cache_key] = path # Lưu vào cache
            return list(path)
            
        for move, nr, nc in get_neighbors(curr_r, curr_c, grid, N):
            tentative_g = g_score[(curr_r, curr_c)] + 1
            if (nr, nc) not in g_score or tentative_g < g_score[(nr, nc)]:
                g_score[(nr, nc)] = tentative_g
                f_score = tentative_g + manhattan(nr, nc, goal_r, goal_c)
                heapq.heappush(open_set, (f_score, nr, nc, path + [move]))
                
    # Không tìm thấy đường
    PATH_CACHE[cache_key] = []
    return []