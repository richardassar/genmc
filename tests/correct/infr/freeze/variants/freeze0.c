/* clang emits a freeze for __builtin_nondeterministic_value. */
volatile int sink;
int main(void)
{
	int x = 0;
	sink = __builtin_nondeterministic_value(x);
	return 0;
}
