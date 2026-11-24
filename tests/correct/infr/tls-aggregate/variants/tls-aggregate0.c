/* GitHub issue #49: a thread-local array. */
__thread int vals[3];
__thread int val;
int main(void) { vals[1] = 2; return vals[1] == 2 ? 0 : 1; }
