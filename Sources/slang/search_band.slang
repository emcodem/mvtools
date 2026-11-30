// Band walker of the anti-diagonal wavefront search: search_fix.slang compiled with MVC_TEAMS = 4 (group-shared state
// for four teams of 256 threads; the other kernels of that file are left out, see the end of it).
#define MVC_TEAMS 4
#include "search_fix.slang"
