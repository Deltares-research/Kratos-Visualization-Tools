lc = 0.5;
lc2=0.125;

Point(1) = {0, 0, 0, lc};
Point(2) = {1.62, 0, 0, lc};
Point(3) = {0, 4, 0, lc};
Point(4) = {1.62, 4, 0, lc};

Point(5) = {1.62, 2, 0, lc2};

Line(1)={1,2};
Line(2)={1,3};
Line(3)={3,4};
Line(5)={2,5};
Line(6)={5,4};

//+
Curve Loop(1) = {2, 3, -6, -5, -1};
//+
Plane Surface(1) = {1};
//+
Physical Curve("left_boundary", 7) = {2};
//+
Physical Curve("right_boundary", 8) = {6, 5};
//+
Physical Curve("bottom", 9) = {1};
//+
Physical Surface("porous", 10) = {1};

Mesh.ElementOrder = 2;
Mesh 2;