struct C { int v; };
int main() { C *c = new C{1}; delete c; return 0; }
