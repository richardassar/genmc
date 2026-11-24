#include <assert.h>
#include <pthread.h>

/* Each thread has its own copy of a thread-local array, initialised from the
 * array initializer. */

__thread int vals[3] = {1, 2, 3};

void *thread_1(void *arg)
{
	vals[1] = 5;
	assert(vals[0] == 1 && vals[1] == 5 && vals[2] == 3);
	return NULL;
}

int main()
{
	pthread_t t;
	pthread_create(&t, NULL, thread_1, NULL);
	pthread_join(t, NULL);
	assert(vals[0] == 1 && vals[1] == 2 && vals[2] == 3);
	return 0;
}
