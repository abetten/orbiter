// colored_graph.cpp
//
// Anton Betten
//
// started:  October 28, 2012




#include "../combinatorics/graph_theory/Clique/KClique.h"
#include "../combinatorics/graph_theory/Clique/RainbowClique.h"
#include "foundations.h"


using namespace std;


namespace orbiter {
namespace layer1_foundations {
namespace combinatorics {
namespace graph_theory {



colored_graph::colored_graph()
{
	Record_birth();

	//fname_base[0] = 0;
	nb_points = nb_colors = nb_colors_per_vertex = 0;
	//bitvector_length = 0;
	L = 0;

	points = NULL;
	point_color = NULL;

	user_data_size = 0;
	user_data = NULL;

	f_ownership_of_bitvec = false;
	Bitvec = NULL;
	//bitvector_adjacency = NULL;
	f_has_list_of_edges = false;
	nb_edges = 0;
	list_of_edges = NULL;

	Colored_graph_cliques = NEW_OBJECT(colored_graph_cliques);
	Colored_graph_cliques->init(this, 0);

}

colored_graph::~colored_graph()
{
	Record_death();
	int verbose_level = 0;
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::~colored_graph" << endl;
	}
	if (user_data) {
		if (f_v) {
			cout << "colored_graph::~colored_graph user_data" << endl;
		}
		FREE_lint(user_data);
	}
	if (points) {
		if (f_v) {
			cout << "colored_graph::~colored_graph points" << endl;
		}
		FREE_lint(points);
	}
	if (point_color) {
		if (f_v) {
			cout << "colored_graph::~colored_graph point_color" << endl;
		}
		FREE_int(point_color);
	}
	if (f_ownership_of_bitvec) {
#if 0
		if (bitvector_adjacency) {
			if (f_v) {
				cout << "colored_graph::~colored_graph "
						"bitvector_adjacency" << endl;
			}
			FREE_uchar(bitvector_adjacency);
		}
#else
		if (Bitvec) {
			FREE_OBJECT(Bitvec);
			Bitvec = NULL;
		}
#endif
	}
	if (list_of_edges) {
		if (f_v) {
			cout << "colored_graph::~colored_graph list_of_edges" << endl;
		}
		FREE_int(list_of_edges);
	}

	if (Colored_graph_cliques) {
		FREE_OBJECT(Colored_graph_cliques);
	}
	if (f_v) {
		cout << "colored_graph::~colored_graph" << endl;
	}
}

void colored_graph::compute_edges(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	long int i, j, nb, a;
	combinatorics::other_combinatorics::combinatorics_domain Combi;

	if (f_v) {
		cout << "colored_graph::compute_edges" << endl;
	}
	if (f_has_list_of_edges) {
		cout << "colored_graph::compute_edges "
				"f_has_list_of_edges" << endl;
		exit(1);
	}
	nb = 0;
	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++) {
			if (is_adjacent(i, j)) {
				nb++;
			}
		}
	}
	list_of_edges = NEW_int(nb);
	nb_edges = 0;
	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++) {
			if (is_adjacent(i, j)) {
				a = Combi.ij2k_lint(i, j, nb_points);
				list_of_edges[nb_edges++] = a;
			}
		}
	}
	if (nb_edges != nb) {
		cout << "colored_graph::compute_edges nb_edges != nb" << endl;
		exit(1);
	}

	f_has_list_of_edges = true;
	if (f_v) {
		cout << "colored_graph::compute_edges done" << endl;
	}
}


int colored_graph::is_adjacent(
		int i, int j)
{
	combinatorics::other_combinatorics::combinatorics_domain Combi;

	if (i == j) {
		return false;
	}
	if (i > j) {
		return is_adjacent(j, i);
	}
	long int k;
	
	k = Combi.ij2k_lint(i, j, nb_points);
	return Bitvec->s_i(k);
}

void colored_graph::set_adjacency(
		int i, int j, int a)
{
	combinatorics::other_combinatorics::combinatorics_domain Combi;
	long int k;

	k = Combi.ij2k_lint(i, j, nb_points);
	Bitvec->m_i(k, a);
}

void colored_graph::set_adjacency_k(
		long int k, int a)
{
	combinatorics::other_combinatorics::combinatorics_domain Combi;

	Bitvec->m_i(k, a);
}

long int colored_graph::hash()
{
	int *adj;
	int i, j, k;
	int N;
	long int hash;

	N = BINOMIAL2(nb_points);

	//N = (nb_points * (nb_points - 1)) >> 1;

	adj = NEW_int(N);
	Int_vec_zero(adj, N);
	k = 0;
	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++, k++) {
			if (is_adjacent(i, j)) {
				adj[k] = 1;
			}
		}
	}
	hash = miscellaneous::orbiter_kernel_system::Orbiter->Int_vec->hash(adj, N, 1);
	return hash;
}

std::string colored_graph::stringify_adjacency_list()
{
	combinatorics::other_combinatorics::combinatorics_domain Combi;

	int *adj;
	int i, j, k;
	int N;
	string s;

	N = BINOMIAL2(nb_points);

	//N = (nb_points * (nb_points - 1)) >> 1;

	adj = NEW_int(N);
	Int_vec_zero(adj, N);
	k = 0;
	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++, k++) {
			if (is_adjacent(i, j)) {
				adj[k] = 1;
			}
		}
	}
	s = Int_vec_stringify(adj, N);
	return s;
}

void colored_graph::partition_by_color_classes(
	int *&partition, int *&partition_first, 
	int &partition_length, 
	int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, l, c;

	if (f_v) {
		cout << "colored_graph::partition_by_color_classes" << endl;
	}
	if (nb_colors_per_vertex != 1) {
		cout << "colored_graph::partition_by_color_classes "
				"nb_colors_per_vertex != 1" << endl;
		exit(1);
	}
	partition = NEW_int(nb_colors);
	partition_first = NEW_int(nb_colors + 1);
	partition_length = nb_colors;
	partition_first[0] = 0;
	i = 0;
	for (c = 0; c < nb_colors; c++) {
		l = 0;
		while (i < nb_points) {
			if (point_color[i] != c) {
				break;
			}
			l++;
			i++;
		}
		partition[c] = l;
		partition_first[c + 1] = i;
	}
	if (f_v) {
		cout << "colored_graph::partition_by_color_classes done" << endl;
	}
}

void colored_graph::powers_of_adjacency_matrix(
		int k_max,
		int *&M,
		int verbose_level)
// M will be of size (k_max + 1) * N where N = nb_points * nb_points
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::powers_of_adjacency_matrix" << endl;
	}
	int *A;
	int *Ak;
	int *C;
	int i, j;
	int N;
	string s;

	N = nb_points * nb_points;

	A = NEW_int(N);
	Ak = NEW_int(N);
	C = NEW_int(N);
	M = NEW_int((k_max + 1) * N);

	// A^0 = I
	Int_vec_zero(A, N);
	for (i = 0; i < nb_points; i++) {
		A[i * nb_points + i] = 1;
	}
	Int_vec_copy(A, M, N);


	// A^1 = A
	for (i = 0; i < nb_points; i++) {
		A[i * nb_points + i] = 0;
		for (j = i + 1; j < nb_points; j++) {
			if (is_adjacent(i, j)) {
				A[i * nb_points + j] = 1;
				A[j * nb_points + i] = 1;
			}
		}
	}
	Int_vec_copy(A, M + N, N);

	int k, c, h;

	k = 1;
	Int_vec_copy(A, Ak, N);

	while (k < k_max) {
		for (i = 0; i < nb_points; i++) {
			for (j = 0; j < nb_points; j++) {
				c = 0;
				for (h = 0; h < nb_points; h++) {
					c += A[i * nb_points + h] * Ak[h * nb_points + j];
				}
				C[i * nb_points + j] = c;
			}
		}
		k++;
		Int_vec_copy(C, Ak, N);
		Int_vec_copy(Ak, M + k * N, N);

	}

	FREE_int(A);
	FREE_int(Ak);
	FREE_int(C);
	if (f_v) {
		cout << "colored_graph::powers_of_adjacency_matrix done" << endl;
	}
}

colored_graph *colored_graph::sort_by_color_classes(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::sort_by_color_classes" << endl;
	}
	if (nb_colors_per_vertex != 1) {
		cout << "colored_graph::sort_by_color_classes "
				"nb_colors_per_vertex != 1" << endl;
		exit(1);
	}

	miscellaneous::data_structures::tally C;

	C.init(point_color, nb_points, false, 0);
	if (f_v) {
		cout << "point color distribution: ";
		C.print_bare(true);
		cout << endl;
	}

	int *A;
	long int *Pts;
	int *Color;
	int i, j, I, J, f1, l1, f2, l2, ii, jj, idx1, idx2, aij;

	A = NEW_int((long int) nb_points * (long int) nb_points);
	Pts = NEW_lint(nb_points);
	Color = NEW_int(nb_points);
	for (I = 0; I < C.nb_types; I++) {
		f1 = C.type_first[I];
		l1 = C.type_len[I];
		for (i = 0; i < l1; i++) {
			ii = f1 + i;
			idx1 = C.sorting_perm_inv[ii];
			Color[ii] = point_color[idx1];
			Pts[ii] = points[idx1];
		}
	}
	
	for (I = 0; I < C.nb_types; I++) {
		f1 = C.type_first[I];
		l1 = C.type_len[I];
		for (J = 0; J < C.nb_types; J++) {
			f2 = C.type_first[J];
			l2 = C.type_len[J];
			for (i = 0; i < l1; i++) {
				ii = f1 + i;
				idx1 = C.sorting_perm_inv[ii];
				for (j = 0; j < l2; j++) {
					jj = f2 + j;
					idx2 = C.sorting_perm_inv[jj];
					aij = is_adjacent(idx1, idx2);
					A[ii * nb_points + jj] = aij;
				}
			}
		}
	}

	colored_graph *CG;

	CG = NEW_OBJECT(colored_graph);
	CG->init_adjacency(nb_points, nb_colors, 1 /* nb_colors_per_vertex */,
		Color, A,
		label, label_tex,
		0 /* verbose_level */);
	CG->init_user_data(user_data, user_data_size,
			0 /* verbose_level */);
	Lint_vec_copy(Pts, CG->points, nb_points);
	FREE_int(A);	
	FREE_int(Color);	
	FREE_lint(Pts);

	cout << "-partition \"";
	for (I = 0; I < C.nb_types; I++) {
		l1 = C.type_len[I];
		cout << l1;
		if (I < C.nb_types - 1) {
			cout << ", ";
		}
	}
	cout << "\"" << endl;
	
	if (f_v) {
		cout << "colored_graph::sort_by_color_classes done" << endl;
	}
	return CG;
}

colored_graph *colored_graph::subgraph_by_color_classes(
		int c, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::subgraph_by_color_classes c=" << c << endl;
	}
	if (nb_colors_per_vertex != 1) {
		cout << "colored_graph::subgraph_by_color_classes "
				"nb_colors_per_vertex != 1" << endl;
		exit(1);
	}

	miscellaneous::data_structures::tally C;

	C.init(point_color, nb_points, false, 0);
	if (f_v) {
		cout << "point color distribution: ";
		C.print_bare(true);
		cout << endl;
	}

	int *A;
	long int *Pts;
	int *Color;
	int i, j, I, f, l, ii, jj, idx1, idx2;

	I = C.determine_class_by_value(c);
	f = C.type_first[I];
	l = C.type_len[I];

	A = NEW_int(l * l);
	Pts = NEW_lint(l);
	Color = NEW_int(l);

	Int_vec_zero(A, l * l);

	for (i = 0; i < l; i++) {
		ii = f + i;
		idx1 = C.sorting_perm_inv[ii];
		Color[i] = point_color[idx1];
		Pts[i] = points[idx1];
	}

	for (i = 0; i < l; i++) {
		ii = f + i;
		idx1 = C.sorting_perm_inv[ii];
		for (j = i + 1; j < l; j++) {
			jj = f + j;
			idx2 = C.sorting_perm_inv[jj];
			if (is_adjacent(idx1, idx2)) {
				A[i * l + j] = 1;
				A[j * l + i] = 1;
			}
		}
	}

	colored_graph *CG;

	CG = NEW_OBJECT(colored_graph);
	CG->init_adjacency(
			l /* nb_points */, 1 /*nb_colors */, 1 /* nb_colors_per_vertex*/,
			Color, A,
			label, label_tex,
			0 /* verbose_level */);
	CG->init_user_data(
			user_data, user_data_size,
			0 /* verbose_level */);
	Lint_vec_copy(Pts, CG->points, l);
	FREE_int(A);
	FREE_int(Color);
	FREE_lint(Pts);

	if (f_v) {
		cout << "colored_graph::subgraph_by_color_classes done" << endl;
	}
	return CG;
}

colored_graph *colored_graph::subgraph_by_color_classes_with_condition(
		int *seed_pts, int nb_seed_pts,
		int c, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::subgraph_by_color_classes_with_condition "
				"c=" << c << " nb_seed_pts=" << nb_seed_pts << endl;
	}
	if (nb_colors_per_vertex != 1) {
		cout << "colored_graph::subgraph_by_color_classes_with_condition "
				"nb_colors_per_vertex != 1" << endl;
		exit(1);
	}

	miscellaneous::data_structures::tally C;

	C.init(point_color, nb_points, false, 0);
	if (f_v) {
		cout << "point color distribution: ";
		C.print_bare(true);
		cout << endl;
	}

	int *A;
	long int *Pts;
	int nb_pts;
	int *Color;
	int i, j, I, f, l, ii, jj, idx1, idx2;

	I = C.determine_class_by_value(c);
	f = C.type_first[I];
	l = C.type_len[I];

	Pts = NEW_lint(l);
	Color = NEW_int(l);


	nb_pts = 0;
	for (i = 0; i < l; i++) {
		ii = f + i;
		idx1 = C.sorting_perm_inv[ii];
		if (point_color[idx1] != c) {
			cout << "colored_graph::subgraph_by_color_classes_with_condition "
					"point_color[idx1] != c" << endl;
			exit(1);
		}
		for (j = 0; j < nb_seed_pts; j++) {
			if (!is_adjacent(idx1, seed_pts[j])) {
				break;
			}
		}
		if (j < nb_seed_pts) {
			continue;
		}
		Color[nb_pts] = c;
		Pts[nb_pts] = points[idx1];
		nb_pts++;
	}

	A = NEW_int(nb_pts * nb_pts);
	Int_vec_zero(A, nb_pts * nb_pts);

	for (i = 0; i < nb_pts; i++) {
		ii = f + i;
		idx1 = C.sorting_perm_inv[ii];
		for (j = i + 1; j < nb_pts; j++) {
			jj = f + j;
			idx2 = C.sorting_perm_inv[jj];
			if (is_adjacent(idx1, idx2)) {
				A[i * nb_pts + j] = 1;
				A[j * nb_pts + i] = 1;
			}
		}
	}
	if (f_v) {
		cout << "colored_graph::subgraph_by_color_classes_with_condition "
				"subgraph has " << nb_pts << " vertices" << endl;
	}

	colored_graph *CG;

	CG = NEW_OBJECT(colored_graph);
	CG->init_adjacency(nb_pts /* nb_points */,
			nb_colors, 1 /* nb_colors_per_vertex */,
			Color, A,
			label, label_tex,
			0 /* verbose_level */);
	CG->init_user_data(user_data, user_data_size,
			0 /* verbose_level */);
	Lint_vec_copy(Pts, CG->points, nb_pts);
	FREE_int(A);
	FREE_int(Color);
	FREE_lint(Pts);

	if (f_v) {
		cout << "colored_graph::subgraph_by_color_classes_with_condition "
				"done" << endl;
	}
	return CG;
}

void colored_graph::print()
{
	int i;
	
	cout << "colored graph with " << nb_points << " points and "
			<< nb_colors << " colors" << endl;

#if 0
	cout << "i : point_label[i] : point_color[i]" << endl;
	for (i = 0; i < nb_points; i++) {
		cout << i << " : " << points[i] << " : " << point_color[i] << endl;
		}
	cout << endl;
#endif
	

	string str;


	str = stringify_adjacency_list();

	cout << "adjacency list: " << str << endl;

	miscellaneous::data_structures::tally C;

	C.init(point_color, nb_points, true, 0);

	int I, f1, l1, ii, idx1;

	cout << "color : size  of color class: color class" << endl;
	for (I = 0; I < C.nb_types; I++) {
		f1 = C.type_first[I];
		l1 = C.type_len[I];
		cout << I << " : " << l1 << " : ";
		for (i = 0; i < l1; i++) {
			ii = f1 + i;
			idx1 = C.sorting_perm_inv[ii];
			cout << idx1;
			if (i < l1 - 1) {
				cout << ", ";
			}
		}
		cout << endl;
	}
	cout << endl;
	

	cout << "point colors: ";
	C.print_first(true);
	cout << endl;

	cout << "color class sizes: ";
	C.print_second(true);
	cout << endl;

#if 0
	int *A;
	int j, J, f2, l2, jj, idx2, aij;
	cout << "Adjacency (blocked off by color classes):" << endl;
	for (i = 0; i < nb_points; i++) {
		for (j = 0; j < nb_points; j++) {
			aij = is_adjacent(i, j);
			cout << aij;
			}
		cout << endl;
		}


	A = NEW_int(nb_points * nb_points);
	for (I = 0; I < C.nb_types; I++) {
		f1 = C.type_first[I];
		l1 = C.type_len[I];
		for (J = 0; J < C.nb_types; J++) {
			f2 = C.type_first[J];
			l2 = C.type_len[J];
			cout << "block (" << I << "," << J << ")" << endl;
			for (i = 0; i < l1; i++) {
				ii = f1 + i;
				idx1 = C.sorting_perm_inv[ii];
				for (j = 0; j < l2; j++) {
					jj = f2 + j;
					idx2 = C.sorting_perm_inv[jj];
					aij = is_adjacent(idx1, idx2);
					cout << aij;
					}
				cout << endl;
				}
			cout << endl;
			}
		}
	FREE_int(A);
#endif
}

void colored_graph::print_points_and_colors()
{
	int i;
	
	cout << "colored graph with " << nb_points << " points and "
			<< nb_colors << " colors" << endl;

	cout << "i : points[i] : point_color[i]" << endl;
	for (i = 0; i < nb_points; i++) {
		cout << i << " : " << points[i] << " : " << point_color[i] << endl;
	}
}

void colored_graph::print_adjacency_list()
{
	int i, j;
	int f_first = true;
	
	cout << "Adjacency list:" << endl;
	for (i = 0; i < nb_points; i++) {
		cout << i << " : ";
		f_first = true;
		for (j = 0; j < nb_points; j++) {
			if (i == j) {
				continue;
			}
			if (is_adjacent(i, j)) {
				if (f_first) {
				}
				else {
					cout << ", ";
				}
				cout << j;
				f_first = false;
			}
		}
		cout << endl;
	}
	cout << "Adjacency list using point labels:" << endl;
	for (i = 0; i < nb_points; i++) {
		cout << points[i] << " : ";
		f_first = true;
		for (j = 0; j < nb_points; j++) {
			if (i == j) {
				continue;
			}
			if (is_adjacent(i, j)) {
				if (f_first) {
				}
				else {
					cout << ", ";
				}
				cout << points[j];
				f_first = false;
			}
		}
		cout << endl;
	}
	
}

void colored_graph::init_with_point_labels(
		int nb_points,
		int nb_colors, int nb_colors_per_vertex,
		int *colors,
		miscellaneous::data_structures::bitvector *Bitvec,
		int f_ownership_of_bitvec,
		long int *point_labels,
		std::string &label,
		std::string &label_tex,
		int verbose_level)
// point_labels is copied over
{
	int f_v = (verbose_level >= 1);
	
	if (f_v) {
		cout << "colored_graph::init_with_point_labels" << endl;
		cout << "nb_points=" << nb_points << endl;
		cout << "nb_colors=" << nb_colors << endl;
		cout << "nb_colors_per_vertex=" << nb_colors_per_vertex << endl;
	}
	if (f_v) {
		cout << "colored_graph::init_with_point_labels "
				"before init_from_bitvector" << endl;
	}
	init_from_bitvector(
			nb_points, nb_colors, nb_colors_per_vertex,
		colors,
		Bitvec, f_ownership_of_bitvec,
		label, label_tex,
		verbose_level);
	if (f_v) {
		cout << "colored_graph::init_with_point_labels "
				"after init_from_bitvector" << endl;
	}
	if (f_v) {
		cout << "colored_graph::init_with_point_labels "
				"before copying point_labels" << endl;
	}
	Lint_vec_copy(point_labels, points, nb_points);
	if (f_v) {
		cout << "colored_graph::init_with_point_labels "
				"after copying point_labels" << endl;
	}
	if (f_v) {
		cout << "colored_graph::init_with_point_labels done" << endl;
	}
}


void colored_graph::init_basic(
		int nb_points,
	std::string &label, std::string &label_tex,
	int verbose_level)
// allocates Bitvec
{
	int f_v = (verbose_level >= 1);
	int i;

	if (f_v) {
		cout << "colored_graph::init_basic" << endl;
		cout << "nb_points=" << nb_points << endl;
	}
	colored_graph::nb_points = nb_points;
	colored_graph::nb_colors = 0;
	colored_graph::nb_colors_per_vertex = 0;
	colored_graph::label.assign(label);
	colored_graph::label_tex.assign(label_tex);
	if (f_v) {
		cout << "colored_graph::init_basic "
				"colored_graph::label = " << label << endl;
		cout << "colored_graph::init_basic "
				"colored_graph::label_tex = " << label_tex << endl;
	}


	L = ((long int) nb_points * (long int) (nb_points - 1)) >> 1;

	Bitvec = NEW_OBJECT(miscellaneous::data_structures::bitvector);
	Bitvec->allocate(L);
	colored_graph::f_ownership_of_bitvec = true;

	user_data_size = 0;

	points = NEW_lint(nb_points);
	for (i = 0; i < nb_points; i++) {
		points[i] = i;
	}

	point_color = NULL;


	if (f_v) {
		cout << "colored_graph::init_basic" << endl;
	}

}


void colored_graph::init_from_bitvector(
		int nb_points, int nb_colors, int nb_colors_per_vertex,
	int *colors, miscellaneous::data_structures::bitvector *Bitvec,
	int f_ownership_of_bitvec,
	std::string &label, std::string &label_tex,
	int verbose_level)
// colors is copied over
{
	int f_v = (verbose_level >= 1);
	int i;
	
	if (f_v) {
		cout << "colored_graph::init_from_bitvector" << endl;
		cout << "nb_points=" << nb_points << endl;
		cout << "nb_colors=" << nb_colors << endl;
		cout << "nb_colors_per_vertex=" << nb_colors_per_vertex << endl;
	}
	colored_graph::nb_points = nb_points;
	colored_graph::nb_colors = nb_colors;
	colored_graph::nb_colors_per_vertex = nb_colors_per_vertex;
	colored_graph::label.assign(label);
	colored_graph::label_tex.assign(label_tex);
	if (f_v) {
		cout << "colored_graph::init_from_bitvector "
				"colored_graph::label = " << label << endl;
		cout << "colored_graph::init_from_bitvector "
				"colored_graph::label_tex = " << label_tex << endl;
	}


	L = ((long int) nb_points * (long int) (nb_points - 1)) >> 1;


	user_data_size = 0;
	
	points = NEW_lint(nb_points);
	for (i = 0; i < nb_points; i++) {
		points[i] = i;
	}

	if (nb_colors_per_vertex) {
		point_color = NEW_int(nb_points * nb_colors_per_vertex);
		Int_vec_copy(colors, point_color, nb_points * nb_colors_per_vertex);
	}
	else {
		point_color = NULL;
		//Int_vec_zero(point_color, nb_points * nb_colors_per_vertex);
	}
	
	colored_graph::f_ownership_of_bitvec = f_ownership_of_bitvec;
	colored_graph::Bitvec = Bitvec;

	if (f_v) {
		cout << "colored_graph::init_from_bitvector" << endl;
	}

}

void colored_graph::init_no_colors(
		int nb_points,
		miscellaneous::data_structures::bitvector *Bitvec,
		int f_ownership_of_bitvec,
		std::string &label, std::string &label_tex,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int *vertex_colors;

	if (f_v) {
		cout << "colored_graph::init_no_colors" << endl;
		cout << "nb_points=" << nb_points << endl;
	}
	vertex_colors = NEW_int(nb_points);
	Int_vec_zero(vertex_colors, nb_points);

	init_from_bitvector(
			nb_points, 1 /* nb_colors */, 1 /* nb_colors_per_vertex */,
		vertex_colors, Bitvec, f_ownership_of_bitvec,
		label, label_tex,
		verbose_level);

	FREE_int(vertex_colors);
	if (f_v) {
		cout << "colored_graph::init_no_colors done" << endl;
	}
}

void colored_graph::init_adjacency(
		int nb_points,
		int nb_colors, int nb_colors_per_vertex,
		int *colors, int *Adj,
		std::string &label, std::string &label_tex,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	long int i, j, k;
	combinatorics::other_combinatorics::combinatorics_domain Combi;


	if (f_v) {
		cout << "colored_graph::init_adjacency" << endl;
		cout << "nb_points=" << nb_points << endl;
		cout << "nb_colors=" << nb_colors << endl;
	}
	L = ((long int) nb_points * (long int) (nb_points - 1)) >> 1;

	Bitvec = NEW_OBJECT(miscellaneous::data_structures::bitvector);
	Bitvec->allocate(L);
	k = 0;
	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++, k++) {
			if (Adj[i * nb_points + j]) {
				//k = Combi.ij2k_lint(i, j, nb_points);
				Bitvec->m_i(k, 1);
			}
		}
	}
	init_from_bitvector(
			nb_points, nb_colors, nb_colors_per_vertex,
		colors, Bitvec, true /* f_ownership_of_bitvec */,
		label, label_tex,
		verbose_level);

	// do not free bitvec here

	if (f_v) {
		cout << "colored_graph::init_adjacency" << endl;
	}
}

void colored_graph::init_adjacency_upper_triangle(
	int nb_points, int nb_colors, int nb_colors_per_vertex,
	int *colors, int *Adj,
	std::string &label, std::string &label_tex,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);
	long int i, j, k;
	combinatorics::other_combinatorics::combinatorics_domain Combi;


	if (f_v) {
		cout << "colored_graph::init_adjacency_upper_triangle" << endl;
		cout << "nb_points=" << nb_points << endl;
		cout << "nb_colors=" << nb_colors << endl;
		cout << "nb_colors_per_vertex=" << nb_colors_per_vertex << endl;
		}
	L = ((long int) nb_points * (long int) (nb_points - 1)) >> 1;


	Bitvec = NEW_OBJECT(miscellaneous::data_structures::bitvector);
	Bitvec->allocate(L);

	k = 0;
	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++, k++) {
			//k = Combi.ij2k_lint(i, j, nb_points);
			if (Adj[k]) {
				Bitvec->m_i(k, 1);
			}
		}
	}
	init_from_bitvector(
			nb_points, nb_colors, nb_colors_per_vertex,
		colors, Bitvec, true /* f_ownership_of_bitvec */,
		label, label_tex,
		verbose_level);

	// do not free Bitvec here

	if (f_v) {
		cout << "colored_graph::init_adjacency_upper_triangle done" << endl;
	}

}

void colored_graph::init_from_adjacency_no_colors(
		int nb_points,
	int *Adj,
	std::string &label, std::string &label_tex,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int *vertex_colors;

	if (f_v) {
		cout << "colored_graph::init_from_adjacency_no_colors" << endl;
		cout << "nb_points=" << nb_points << endl;
	}
	vertex_colors = NEW_int(nb_points);
	Int_vec_zero(vertex_colors, nb_points);

	init_adjacency(
			nb_points,
			1 /* nb_colors */, 1 /* nb_colors_per_vertex */,
			vertex_colors, Adj,
			label, label_tex,
			verbose_level);

	FREE_int(vertex_colors);
	if (f_v) {
		cout << "colored_graph::init_from_adjacency_no_colors done" << endl;
	}
}

void colored_graph::init_adjacency_two_colors(
		int nb_points,
	int *Adj, int *subset, int sz,
	std::string &label, std::string &label_tex,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int *vertex_colors;
	int i, a;

	if (f_v) {
		cout << "colored_graph::init_adjacency_two_colors" << endl;
		cout << "nb_points=" << nb_points << endl;
		cout << "sz=" << sz << endl;
	}

	vertex_colors = NEW_int(nb_points);
	Int_vec_zero(vertex_colors, nb_points);
	for (i = 0; i < sz; i++) {
		a = subset[i];
		vertex_colors[a] = 1;
	}

	init_adjacency(
			nb_points,
			2 /* nb_colors */, 1 /* nb_colors_per_vertex */,
			vertex_colors, Adj,
			label, label_tex,
			verbose_level);

	FREE_int(vertex_colors);
	if (f_v) {
		cout << "colored_graph::init_adjacency_two_colors done" << endl;
	}
}

void colored_graph::init_user_data(
		long int *data,
	int data_size, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	
	if (f_v) {
		cout << "colored_graph::init_user_data" << endl;
	}
	user_data_size = data_size;
	user_data = NEW_lint(data_size);
	Lint_vec_copy(data, user_data, data_size);
	if (f_v) {
		cout << "colored_graph::init_user_data done" << endl;
	}
}

void colored_graph::save(
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	miscellaneous::orbiter_kernel_system::file_io Fio;

	if (f_v) {
		cout << "colored_graph::save" << endl;
	}

	Fio.save_colored_graph(
			fname,
			nb_points, nb_colors, nb_colors_per_vertex,
			points, point_color,
			user_data, user_data_size,
			Bitvec,
			verbose_level - 1);
	
	if (f_v) {
		cout << "colored_graph::save done" << endl;
	}
}

void colored_graph::save_DIMACS(
		std::string &fname_base, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	graph_theory_domain Graph;

	if (f_v) {
		cout << "colored_graph::save_DIMACS" << endl;
	}

	string fname;

	fname = fname_base + ".dimacs";

	int nb_edges;

	nb_edges = get_nb_edges(verbose_level);

	{
		ofstream ost(fname);

		ost << "p edge " << nb_points << " " << nb_edges << endl;

		int i, j;

		for (i = 0; i < nb_points; i++) {
			for (j = i + 1; j < nb_points; j++) {
				if (is_adjacent(i, j)) {
					ost << "e " << i + 1 << " " << j + 1 << endl;
				}
			}
		}

	}

	miscellaneous::orbiter_kernel_system::file_io Fio;

	if (f_v) {
		cout << "colored_graph::save_DIMACS written file " << fname
				<< " of size " << Fio.file_size(fname) << endl;
	}


	if (f_v) {
		cout << "colored_graph::save_DIMACS done" << endl;
	}
}


// Dimacs format example (remove the // at the beginning of every line):
//p edge 4 3
//e 1 2
//e 2 3
//e 3 4


void colored_graph::load(
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::load" << endl;
	}

	//graph_theory_domain Graph;
	miscellaneous::orbiter_kernel_system::file_io Fio;
	miscellaneous::data_structures::string_tools ST;

	if (f_v) {
		cout << "colored_graph::load "
				"before Fio.load_colored_graph" << endl;
	}
	Fio.load_colored_graph(
			fname,
		nb_points, nb_colors, nb_colors_per_vertex,
		points /*vertex_labels*/, point_color /*vertex_colors*/, 
		user_data, user_data_size, 
		Bitvec,
		verbose_level);
	if (f_v) {
		cout << "colored_graph::load "
				"after Fio.load_colored_graph" << endl;
	}

	f_ownership_of_bitvec = true;

	fname_base.assign(fname);
	ST.replace_extension_with(fname_base, "");


	if (f_v) {
		cout << "colored_graph::load Read file " << fname
				<< " of size " << Fio.file_size(fname.c_str()) << endl;
	}
}

void colored_graph::draw_on_circle(
		std::string &fname,
		miscellaneous::graphics::draw_options *Draw_options,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::draw_on_circle" << endl;
	}
	string fname_full;

	miscellaneous::orbiter_kernel_system::file_io Fio;
	
	fname_full = fname + ".mp";

	{
		miscellaneous::graphics::mp_graphics G;
		int factor_1000 = 1000;

		G.init(fname, Draw_options, verbose_level - 1);

		G.header();

		G.begin_figure(factor_1000);

		draw_on_circle_2(G, Draw_options);

		G.end_figure();
		G.footer();
	
		//G.finish(cout, true);
	}
	if (f_v) {
		cout << "colored_graph::draw_on_circle done" << endl;
	}
}

void colored_graph::draw_on_circle_2(
		miscellaneous::graphics::mp_graphics &G,
		miscellaneous::graphics::draw_options *Draw_options)
{
	int n = nb_points;
	int i, j;
	int *Px, *Py;
	int *Px1, *Py1;
	double phi = 360. / (double) n;
	double rad1 = 5000; // a big circle for the vertices
	double rad2 = 7000; // a bigger circle for the labels
	miscellaneous::orbiter_kernel_system::numerics Num;
	
	Px = NEW_int(n);
	Py = NEW_int(n);
	Px1 = NEW_int(n);
	Py1 = NEW_int(n);
	
	if (true) {
		rad2 = Draw_options->rad;
	}

	for (i = 0; i < n; i++) {
		Num.on_circle_int(Px, Py, i,
				((int)(90. + (double)i * phi)) % 360, rad1);
	}

	if (!Draw_options->f_nodes_empty) {
		int rad_big;

		rad_big = (int)((double)rad1 * 1.2);
		cout << "rad_big=" << rad_big << endl;
		for (i = 0; i < n; i++) {
			Num.on_circle_int(Px1, Py1, i,
					((int)(90. + (double)i * phi)) % 360, rad_big);
			//cout << "i=" << i << " Px=" << Px[i]
			// << " Py=" << Py[i] << endl;
		}
	}

	int edge_color_offset = 0;

	if (Draw_options->f_edge_color_offset) {
		edge_color_offset = Draw_options->edge_color_offset_value;
	}


	G.sl_color(edge_color_offset + 1);

	for (i = 0; i < n; i++) {

		if (i) {
			//continue;
		}
		
		for (j = i + 1; j < n; j++) {
			if (is_adjacent(i, j)) {
				G.polygon2(Px, Py, i, j);
			}
		}
	}

	for (i = 0; i < n; i++) {

#if 0
		G.sf_interior(100);
		G.sf_color(0);
		G.circle(Px[i], Py[i], rad2);
#endif

		int c;

		int offset = 0;

		if (Draw_options->f_node_color_offset) {
			offset = Draw_options->node_color_offset_value;
		}

		if (nb_colors > 1) {

			c = offset + point_color[i];
			// to start with red, use 2 + point_color[i];
		}
		else {
			if (Draw_options->f_node_color) {
				c = offset + Draw_options->node_color_value;
			}
			else {
				c = offset + 1;
			}
		}
		// draw solid:
		G.sf_interior(1);
		G.sf_color(c);
		//G.sf_color(0);
		G.circle(Px[i], Py[i], rad2);

		// draw outline:
		G.sf_interior(0);
		G.sf_color(1);
		//G.sf_color(0);
		G.circle(Px[i], Py[i], rad2);
	}

	if (!Draw_options->f_nodes_empty) {
		string s;

		for (i = 0; i < n; i++) {

			if (Draw_options->f_show_colors) {

				if (nb_colors_per_vertex == 1) {

					s = "$" + std::to_string(i) + "_{" + std::to_string(point_color[i]) + "}$";

				}
				else {

					s = std::to_string(i);

				}
			}
			else {
				s = std::to_string(i);

			}


			G.aligned_text(Px1[i], Py1[i], "", s);
		}
	}
	
	FREE_int(Px);
	FREE_int(Py);
	FREE_int(Px1);
	FREE_int(Py1);
}

void colored_graph::create_bitmatrix(
		miscellaneous::data_structures::bitmatrix *&Bitmatrix,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::create_bitmatrix" << endl;
	}
	long int i, j, k;

	Bitmatrix = NEW_OBJECT(miscellaneous::data_structures::bitmatrix);
	Bitmatrix->init(nb_points, nb_points, verbose_level);
	k = 0;
	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++, k++) {
			//k = Combi.ij2k(i, j, nb_points);
			if (Bitvec->s_i(k)) {
				Bitmatrix->m_ij(i, j, 1);
				Bitmatrix->m_ij(j, i, 1);
			}
		}
	}

	if (f_v) {
		cout << "colored_graph::create_bitmatrix done" << endl;
	}
}


void colored_graph::draw(
		std::string &fname,
		miscellaneous::graphics::draw_options *Draw_options,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::draw" << endl;
	}
	int f_dots = false;
	miscellaneous::data_structures::bitmatrix *Bitmatrix;
	combinatorics::other_combinatorics::combinatorics_domain Combi;
	graph_theory_domain Graph;
	


	create_bitmatrix(Bitmatrix, verbose_level);

	int f_row_grid = false;
	int f_col_grid = false;
	
	Graph.draw_bitmatrix(
			fname,
			Draw_options,
			f_dots,
		false, 0, NULL, 0, NULL, 
		f_row_grid, f_col_grid, 
		true /* f_bitmatrix */, Bitmatrix, NULL,
		nb_points, nb_points,
		false, NULL, verbose_level - 1);
	

	FREE_OBJECT(Bitmatrix);
	
	if (f_v) {
		cout << "colored_graph::draw done" << endl;
	}
}

void colored_graph::draw_Levi(
		std::string &fname,
		miscellaneous::graphics::draw_options *Draw_options,
	int f_partition, int nb_row_parts, int *row_part_first, 
	int nb_col_parts, int *col_part_first, 
	int m, int n, int f_draw_labels, 
	int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int f_dots = false;
	miscellaneous::data_structures::bitmatrix *Bitmatrix;
	long int len, i, j, k;
	combinatorics::other_combinatorics::combinatorics_domain Combi;
	graph_theory_domain Graph;
	
	if (f_v) {
		cout << "colored_graph::draw_Levi" << endl;
	}


	if (m + n != nb_points) {
		cout << "colored_graph::draw_Levi "
				"m + n != nb_points" << endl;
		cout << "m = " << m << endl;
		cout << "n = " << n << endl;
		cout << "nb_points = " << nb_points << endl;
		exit(1);
	}

	len = ((long int) m * (long int) n + 7) >> 3;
	if (f_v) {
		cout << "colored_graph::draw_Levi len = " << len << endl;
	}
	Bitmatrix = NEW_OBJECT(miscellaneous::data_structures::bitmatrix);
	Bitmatrix->init(m + n, m + n, verbose_level);
	for (i = 0; i < m; i++) {
		for (j = 0; j < n; j++) {
			k = Combi.ij2k_lint(i, m + j, nb_points);
			if (Bitvec->s_i(k)) {
				Bitmatrix->m_ij(i, m + j, 1);
				Bitmatrix->m_ij(m + j, i, 1);
			}
		}
	}

	int f_row_grid = false;
	int f_col_grid = false;
	int *labels = NULL;

	if (f_draw_labels) {
		labels = NEW_int(m + n);
		for (i = 0; i < m + n; i++) {
			labels[i] = points[i];
		}
		cout << "colored_graph::draw_Levi label=";
		Int_vec_print(cout, labels, m + n);
		cout << endl;
	}
	
	Graph.draw_bitmatrix(
			fname,
			Draw_options,
			f_dots,
		f_partition, nb_row_parts, row_part_first,
			nb_col_parts, col_part_first,
		f_row_grid, f_col_grid, 
		true /* f_bitmatrix */, Bitmatrix, NULL,
		m, n, 
		f_draw_labels, labels,
		verbose_level - 1);
	

	FREE_OBJECT(Bitmatrix);

	if (f_draw_labels) {
		FREE_int(labels);
	}
	
	if (f_v) {
		cout << "colored_graph::draw_Levi done" << endl;
	}
}

void colored_graph::draw_with_a_given_partition(
		std::string &fname,
		miscellaneous::graphics::draw_options *Draw_options,
		int *parts, int nb_parts,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int f_dots = false;
	int f_row_grid = false;
	int f_col_grid = false;
	miscellaneous::data_structures::bitmatrix *Bitmatrix;
	int i;
	int *P;
	combinatorics::other_combinatorics::combinatorics_domain Combi;
	graph_theory_domain Graph;


	if (f_v) {
		cout << "colored_graph::draw_with_a_given_partition" << endl;
	}

	P = NEW_int(nb_parts + 1);
	P[0] = 0;
	for (i = 0; i < nb_parts; i++) {
		P[i + 1] = P[i] + parts[i];
	}
	
	create_bitmatrix(Bitmatrix, verbose_level);

	Graph.draw_bitmatrix(
			fname,
			Draw_options,
			f_dots,
		true, nb_parts, P, nb_parts, P, 
		f_row_grid, f_col_grid, 
		true /* f_bitmatrix */, Bitmatrix, NULL,
		nb_points, nb_points, 
		false /*f_has_labels*/, NULL /*labels*/,
		verbose_level - 1);


	FREE_OBJECT(Bitmatrix);
	FREE_int(P);
	
	if (f_v) {
		cout << "colored_graph::draw_with_a_given_partition done" << endl;
	}

}

void colored_graph::draw_partitioned(
		std::string &fname,
		miscellaneous::graphics::draw_options *Draw_options,
	int f_labels,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int f_dots = false;
	miscellaneous::data_structures::bitmatrix *Bitmatrix;
	long int len, i, j, k;
	combinatorics::other_combinatorics::combinatorics_domain Combi;
	graph_theory_domain Graph;
	
	if (f_v) {
		cout << "colored_graph::draw_partitioned" << endl;
	}



	len = ((long int) nb_points * (long int) nb_points + 7) >> 3;
	if (f_v) {
		cout << "colored_graph::draw_partitioned len = " << len << endl;
	}


	miscellaneous::data_structures::tally C;

	C.init(point_color, nb_points, false, 0);
	if (f_v) {
		cout << "colored_graph::draw_partitioned we found "
				<< C.nb_types << " classes" << endl;
	}


	Bitmatrix = NEW_OBJECT(miscellaneous::data_structures::bitmatrix);
	Bitmatrix->init(nb_points, nb_points, verbose_level);
	k = 0;
	for (i = 0; i < nb_points; i++) {
		//ii = C.sorting_perm_inv[i];
		for (j = i + 1; j < nb_points; j++, k++) {
			//jj = C.sorting_perm_inv[j];
			//k = Combi.ij2k_lint(ii, jj, nb_vertices);
			if (Bitvec->s_i(k)) {
				Bitmatrix->m_ij(i, j, 1);
				Bitmatrix->m_ij(j, i, 1);
			}
		}
	}

	
	int *part;

	part = NEW_int(C.nb_types + 1);
	for (i = 0; i < C.nb_types; i++) {
		part[i] = C.type_first[i];
	}
	part[C.nb_types] = nb_points;

	int f_row_grid = false;
	int f_col_grid = false;

	Graph.draw_bitmatrix(
			fname,
			Draw_options,
			f_dots,
		true, C.nb_types, part, C.nb_types, part, 
		f_row_grid, f_col_grid, 
		true /* f_bitmatrix */, Bitmatrix, NULL,
		nb_points, nb_points,
		f_labels /*f_has_labels*/,
		C.sorting_perm_inv /*labels*/,
		verbose_level - 1);


	FREE_OBJECT(Bitmatrix);
	FREE_int(part);
	
	if (f_v) {
		cout << "colored_graph::draw_partitioned done" << endl;
	}
}


colored_graph *colored_graph::compute_neighborhood_subgraph(
	int pt,
	miscellaneous::data_structures::fancy_set *&vertex_subset,
	miscellaneous::data_structures::fancy_set *&color_subset,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);
	colored_graph *S;
	int *color_in_graph;
	int *color_in_subgraph;
	long int i, j, l, ii, jj;
	long int *point_labels;
	int c, idx;
	int nb_points_subgraph;
	miscellaneous::data_structures::bitvector *Bitvec;
	miscellaneous::data_structures::sorting Sorting;
	long int *subgraph_user_data;

	if (f_v) {
		cout << "colored_graph::compute_neighborhood_subgraph "
				"of point " << pt << endl;
	}
	if (f_v) {
		cout << "The graph has " << nb_points << " vertices and "
				<< nb_colors << " colors" << endl;
	}
	S = NEW_OBJECT(colored_graph);
	vertex_subset = NEW_OBJECT(miscellaneous::data_structures::fancy_set);
	color_subset = NEW_OBJECT(miscellaneous::data_structures::fancy_set);
	point_labels = NEW_lint(nb_points);

	// new user data = old user data plus the label of the point pt:
	subgraph_user_data = NEW_lint(user_data_size + 1);
	Lint_vec_copy(user_data, subgraph_user_data, user_data_size);
	subgraph_user_data[user_data_size] = points[pt];

	color_in_graph = NEW_int(nb_points * nb_colors_per_vertex);
	color_in_subgraph = NEW_int(nb_points * nb_colors_per_vertex);

	vertex_subset->init(nb_points, 0 /* verbose_level */);
	color_subset->init(nb_colors, 0 /* verbose_level */);
	
	for (i = 0; i < nb_points; i++) {
		if (i == pt) {
			continue;
		}
		if (is_adjacent(i, pt)) {
			for (j = 0; j < nb_colors_per_vertex; j++) {
				c = point_color[i * nb_colors_per_vertex + j];
				color_in_graph[vertex_subset->k * nb_colors_per_vertex + j] = c;
				color_subset->add_element(c);
			}
			point_labels[vertex_subset->k] = points[i];
			vertex_subset->add_element(i);
		}
	}


	nb_points_subgraph = vertex_subset->k;

	color_subset->sort();

	if (f_v) {
		cout << "The subgraph has " << nb_points_subgraph
				<< " vertices and " << color_subset->k
				<< " colors" << endl;
	}

	for (i = 0; i < nb_points_subgraph; i++) {
		for (j = 0; j < nb_colors_per_vertex; j++) {
			c = color_in_graph[i * nb_colors_per_vertex + j];
			if (!Sorting.lint_vec_search(
				color_subset->set, color_subset->k, c, idx, 0)) {
				cout << "error, did not find color" << endl;
				exit(1);
			}
			color_in_subgraph[i * nb_colors_per_vertex + j] = idx;
		}
	}
	
	Bitvec = NEW_OBJECT(miscellaneous::data_structures::bitvector);

	l = ((long int) nb_points_subgraph * (long int) (nb_points_subgraph - 1)) >> 1;


	Bitvec->allocate(l);

	S->init_from_bitvector(
			nb_points_subgraph,
			color_subset->k, nb_colors_per_vertex,
			color_in_subgraph,
			Bitvec, true,
			label, label_tex,
			verbose_level);




	// set the vertex labels:
	Lint_vec_copy(point_labels, S->points, nb_points_subgraph);

	S->init_user_data(subgraph_user_data, user_data_size + 1, verbose_level);

	if (f_v) {
		cout << "colored_graph::compute_neighborhood_subgraph "
				"computing adjacency matrix of subgraph" << endl;
	}
	long int k;

	k = 0;
	for (i = 0; i < nb_points_subgraph; i++) {
		ii = vertex_subset->set[i];
		for (j = i + 1; j < nb_points_subgraph; j++, k++) {
			jj = vertex_subset->set[j];
			if (is_adjacent(ii, jj)) {
				S->set_adjacency_k(k, 1);
				//S->set_adjacency(j, i, 1);
			}
		}
	}
	FREE_lint(subgraph_user_data);
	FREE_lint(point_labels);
	FREE_int(color_in_graph);
	FREE_int(color_in_subgraph);
	if (f_v) {
		cout << "colored_graph::compute_neighborhood_subgraph done" << endl;
	}
	return S;
}


colored_graph *colored_graph::compute_neighborhood_subgraph_based_on_subset(
	long int *subset, int subset_sz,
	miscellaneous::data_structures::fancy_set *&vertex_subset,
	miscellaneous::data_structures::fancy_set *&color_subset,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);
	colored_graph *S;
	int *color_in_graph;
	int *color_in_subgraph;
	long int i, j, l, ii, jj;
	long int *point_labels;
	int c, idx;
	int nb_points_subgraph;
	miscellaneous::data_structures::bitvector *Bitvec;
	miscellaneous::data_structures::sorting Sorting;
	long int *subgraph_user_data;

	if (f_v) {
		cout << "colored_graph::compute_neighborhood_subgraph "
				"of set ";
		Lint_vec_print(cout, subset, subset_sz);
		cout << endl;
	}
	if (f_v) {
		cout << "The graph has " << nb_points << " vertices and "
				<< nb_colors << " colors" << endl;
	}
	S = NEW_OBJECT(colored_graph);
	vertex_subset = NEW_OBJECT(miscellaneous::data_structures::fancy_set);
	color_subset = NEW_OBJECT(miscellaneous::data_structures::fancy_set);
	point_labels = NEW_lint(nb_points);

	// new user data = old user data plus the label of the point pt:
	subgraph_user_data = NEW_lint(user_data_size + subset_sz);
	Lint_vec_copy(user_data, subgraph_user_data, user_data_size);
	Lint_vec_copy(subset, subgraph_user_data + user_data_size, subset_sz);

	color_in_graph = NEW_int(nb_points * nb_colors_per_vertex);
	color_in_subgraph = NEW_int(nb_points * nb_colors_per_vertex);

	vertex_subset->init(nb_points, 0 /* verbose_level */);
	color_subset->init(nb_colors, 0 /* verbose_level */);

	for (i = 0; i < nb_points; i++) {
		for (j = 0; j < subset_sz; j++) {
			if (i == subset[j]) {
				break;
			}
		}
		if (j < subset_sz) {
			continue;
		}
		for (j = 0; j < subset_sz; j++) {
			if (!is_adjacent(i, subset[j])) {
				break;
			}
		}
		if (j < subset_sz) {
			continue;
		}
		for (j = 0; j < nb_colors_per_vertex; j++) {
			c = point_color[i * nb_colors_per_vertex + j];
			color_in_graph[vertex_subset->k * nb_colors_per_vertex + j] = c;
			color_subset->add_element(c);
		}
		point_labels[vertex_subset->k] = i; //points[i];
		vertex_subset->add_element(i);
	}


	nb_points_subgraph = vertex_subset->k;

	color_subset->sort();

	if (f_v) {
		cout << "The subgraph has " << nb_points_subgraph
				<< " vertices and " << color_subset->k
				<< " colors" << endl;
	}

	for (i = 0; i < nb_points_subgraph; i++) {
		for (j = 0; j < nb_colors_per_vertex; j++) {
			c = color_in_graph[i * nb_colors_per_vertex + j];
			if (!Sorting.lint_vec_search(
				color_subset->set, color_subset->k, c, idx, 0)) {
				cout << "error, did not find color" << endl;
				exit(1);
			}
			color_in_subgraph[i * nb_colors_per_vertex + j] = idx;
		}
	}

	Bitvec = NEW_OBJECT(miscellaneous::data_structures::bitvector);

	l = ((long int) nb_points_subgraph * (long int) (nb_points_subgraph - 1)) >> 1;


	Bitvec->allocate(l);

	S->init_from_bitvector(
			nb_points_subgraph,
			color_subset->k, nb_colors_per_vertex,
			color_in_subgraph,
			Bitvec, true,
			label, label_tex,
			0 /*verbose_level*/);




	// set the vertex labels:
	Lint_vec_copy(point_labels, S->points, nb_points_subgraph);

	S->init_user_data(subgraph_user_data,
			user_data_size + subset_sz, verbose_level);

	if (f_v) {
		cout << "colored_graph::compute_neighborhood_subgraph "
				"computing adjacency matrix of subgraph" << endl;
	}
	long int k;

	k = 0;
	for (i = 0; i < nb_points_subgraph; i++) {
		ii = vertex_subset->set[i];
		for (j = i + 1; j < nb_points_subgraph; j++, k++) {
			jj = vertex_subset->set[j];
			if (is_adjacent(ii, jj)) {
				S->set_adjacency_k(k, 1);
				//S->set_adjacency(j, i, 1);
			}
		}
	}
	FREE_lint(subgraph_user_data);
	FREE_lint(point_labels);
	FREE_int(color_in_graph);
	FREE_int(color_in_subgraph);
	if (f_v) {
		cout << "colored_graph::compute_neighborhood_subgraph done" << endl;
	}
	return S;
}


void colored_graph::common_neighbors(
	int *Pts, int nb_pts,
	miscellaneous::data_structures::fancy_set *&vertex_subset,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::common_neighbors "
				"of set ";
		Int_vec_print(cout, Pts, nb_pts);
		cout << endl;
	}
	if (f_v) {
		cout << "The graph has " << nb_points << " vertices and "
				<< nb_colors << " colors" << endl;
	}
	vertex_subset = NEW_OBJECT(miscellaneous::data_structures::fancy_set);

	vertex_subset->init(nb_points, 0 /* verbose_level */);

	int i, j;
	for (i = 0; i < nb_points; i++) {

		for (j = 0; j < nb_pts; j++) {
			if (!is_adjacent(i, Pts[j])) {
				break;
			}
		}
		if (j == nb_pts) {
			vertex_subset->add_element(i);
		}
	}

}





void colored_graph::export_to_magma(
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::export_to_magma" << endl;
	}

	miscellaneous::l1_interfaces::interface_magma_low Interface;

	if (f_v) {
		cout << "colored_graph::export_to_magma "
				"before Interface.export_colored_graph_to_magma" << endl;
	}
	Interface.export_colored_graph_to_magma(
			this,
			fname, verbose_level);
	if (f_v) {
		cout << "colored_graph::export_to_magma "
				"after Interface.export_colored_graph_to_magma" << endl;
	}


	if (f_v) {
		cout << "colored_graph::export_to_magma" << endl;
	}
}

void colored_graph::export_to_maple(
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j, h;
	int nb_edges;
	miscellaneous::orbiter_kernel_system::file_io Fio;

	if (f_v) {
		cout << "colored_graph::export_to_maple" << endl;
	}
	{
		ofstream fp(fname);




		//4
		//6
		//1 2   1 3   1 4   2 3   2 4   3 4
		//3 4
		//The first integer 4 is the number of vertices.  
		// The second integer 6 is the number of edges. 
		// This is followed by the edges on multiple lines with more 
		// than one edge per line. 
		// To read the graph back into Maple you would do
		//G := ImportGraph(K4, edges);


		fp << nb_points << endl;

		nb_edges = 0;
		for (i = 0; i < nb_points; i++) {
			for (j = i + 1; j < nb_points; j++) {
				if (is_adjacent(i, j)) {
					nb_edges++;
				}
			}

		}
		fp << nb_edges << endl;
		h = 0;
		for (i = 0; i < nb_points; i++) {
			for (j = i + 1; j < nb_points; j++) {
				if (is_adjacent(i, j)) {
					h++;
					fp << i + 1 << " " << j + 1 << " ";
					if ((h % 10) == 0) {
						fp << endl;
					}
				}
			}
		}
		fp << endl;
		fp << endl;



	}
	if (f_v) {
		cout << "Written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}

	if (f_v) {
		cout << "colored_graph::export_to_maple" << endl;
	}
}

void colored_graph::export_to_file(
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j;
	miscellaneous::orbiter_kernel_system::file_io Fio;

	if (f_v) {
		cout << "colored_graph::export_to_file" << endl;
	}
	{
		ofstream fp(fname);

		fp << "[" << endl;
		for (i = 0; i < nb_points; i++) {



			fp << "[";
			for (j = 0; j < nb_points; j++) {
				if (is_adjacent(i, j)) {
					fp << "1";
				}
				else {
					fp << "0";
				}
				if (j < nb_points - 1) {
					fp << ",";
				}
			}
			fp << "]";
			if (i < nb_points - 1) {
				fp << ", " << endl;
			}
		}
		fp << "];" << endl;

		


	}
	if (f_v) {
		cout << "Written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}

	if (f_v) {
		cout << "colored_graph::export_to_file" << endl;
	}
}

void colored_graph::export_to_text(
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j;
	miscellaneous::orbiter_kernel_system::file_io Fio;

	if (f_v) {
		cout << "colored_graph::export_to_text" << endl;
	}

	{
		ofstream fp(fname);

		fp << "" << endl;
		for (i = 0; i < nb_points; i++) {



			fp << "";
			for (j = 0; j < nb_points; j++) {
				if (is_adjacent(i, j)) {
					fp << "1";
				}
				else {
					fp << "0";
				}
				if (j < nb_points - 1) {
					fp << ", ";
				}
			}
			fp << "";
			if (i < nb_points - 1) {
				fp << " " << endl;
			}
		}
		fp << "" << endl;
	}

	if (f_v) {
		cout << "Written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}

	if (f_v) {
		cout << "colored_graph::export_to_text" << endl;
	}
}

void colored_graph::export_laplacian_to_file(
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j, d;
	miscellaneous::orbiter_kernel_system::file_io Fio;

	if (f_v) {
		cout << "colored_graph::export_laplacian_to_file" << endl;
	}
	{
		ofstream fp(fname);

		fp << "[" << endl;
		for (i = 0; i < nb_points; i++) {


			d = 0;
			for (j = 0; j < nb_points; j++) {
				if (j == i) {
					continue;
				}
				if (is_adjacent(i, j)) {
					d++;
				}
			}

			fp << "[";
			for (j = 0; j < nb_points; j++) {
				if (j == i) {
					fp << d;
				}
				else {
					if (is_adjacent(i, j)) {
						fp << "-1";
					}
					else {
						fp << "0";
					}
				}
				if (j < nb_points - 1) {
					fp << ",";
				}
			}
			fp << "]";
			if (i < nb_points - 1) {
				fp << ", " << endl;
			}
		}
		fp << "];" << endl;

		


	}
	cout << "Written file " << fname << " of size "
			<< Fio.file_size(fname) << endl;

	if (f_v) {
		cout << "colored_graph::export_laplacian_to_file" << endl;
	}
}

void colored_graph::export_to_file_matlab(
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j;
	miscellaneous::orbiter_kernel_system::file_io Fio;

	if (f_v) {
		cout << "colored_graph::export_to_file_matlab" << endl;
	}
	{
		ofstream fp(fname);

		fp << "A = [" << endl;
		for (i = 0; i < nb_points; i++) {



			//fp << "[";
			for (j = 0; j < nb_points; j++) {
				if (is_adjacent(i, j)) {
					fp << "1";
				}
				else {
					fp << "0";
				}
				if (j < nb_points - 1) {
					fp << ",";
				}
			}
			//fp << "]";
			if (i < nb_points - 1) {
				fp << "; " << endl;
			}
		}
		fp << "]" << endl;

	}
	cout << "Written file " << fname << " of size "
			<< Fio.file_size(fname) << endl;

	if (f_v) {
		cout << "colored_graph::export_to_file" << endl;
	}
}

void colored_graph::export_to_csv(
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j;
	int *M;
	miscellaneous::orbiter_kernel_system::file_io Fio;

	if (f_v) {
		cout << "colored_graph::export_to_csv" << endl;
	}

	M = NEW_int(nb_points * nb_points);
	Int_vec_zero(M, nb_points * nb_points);

	for (i = 0; i < nb_points; i++) {
		for (j = 0; j < nb_points; j++) {
			if (is_adjacent(i, j)) {
				M[i * nb_points + j] = 1;
			}
		}
	}


	Fio.Csv_file_support->int_matrix_write_csv(
			fname, M, nb_points, nb_points);

	cout << "Written file " << fname << " of size "
			<< Fio.file_size(fname) << endl;

	if (f_v) {
		cout << "colored_graph::export_to_csv done" << endl;
		}
}


void colored_graph::export_to_graphviz(
		std::string &fname, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j;
	int *M;
	miscellaneous::orbiter_kernel_system::file_io Fio;
	miscellaneous::data_structures::string_tools ST;

	if (f_v) {
		cout << "colored_graph::export_to_graphviz" << endl;
	}

	M = NEW_int(nb_points * nb_points);
	Int_vec_zero(M, nb_points * nb_points);

	for (i = 0; i < nb_points; i++) {
		for (j = 0; j < nb_points; j++) {
			if (is_adjacent(i, j)) {
				M[i * nb_points + j] = 1;
			}
		}
	}

	{
		ofstream ost(fname);

		string label;

		label.assign(fname);
		ST.chop_off_extension(label);

		ost << "graph " << label << " {" << std::endl;

		//export_graphviz_recursion(ost);
		for (i = 0; i < nb_points; i++) {
			ost << i << " [label=\"" << i << "\" ]" << endl;
			for (j = i + 1; j < nb_points; j++) {
				if (is_adjacent(i, j)) {

					ost << i << " -- " << j << endl;
				}
			}
		}

		ost << "}" << std::endl;

	}
	//Fio.int_matrix_write_csv(fname, M, nb_points, nb_points);

	if (f_v) {
		cout << "Written file " << fname << " of size "
				<< Fio.file_size(fname) << endl;
	}

	if (f_v) {
		cout << "colored_graph::export_to_graphviz done" << endl;
	}
}


void colored_graph::early_test_func_for_path_and_cycle_search(
		long int *S, int len,
		long int *candidates, int nb_candidates,
		long int *good_candidates, int &nb_good_candidates,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);
	//int f_vv = (verbose_level >= 2);
	long int i, j, a, b, /*pt,*/ x, y;
	int *v;
	combinatorics::other_combinatorics::combinatorics_domain Combi;

	if (f_v) {
		cout << "colored_graph::early_test_func_for_path_and_"
				"cycle_search checking set ";
		Lint_vec_print(cout, S, len);
		cout << endl;
		cout << "candidate set of size "
				<< nb_candidates << ":" << endl;
		Lint_vec_print(cout, candidates, nb_candidates);
		cout << endl;
	}
	if (len == 0) {
		nb_good_candidates = nb_candidates;
		Lint_vec_copy(candidates, good_candidates, nb_candidates);
		return;
	}

	v = NEW_int(nb_points);
	Int_vec_zero(v, nb_points);

	//pt = S[len - 1];

	for (i = 0; i < len; i++) {
		a = S[i];
		b = list_of_edges[a];
		Combi.k2ij_lint(b, x, y, nb_points);
		v[x]++;
		v[y]++;
	}

	nb_good_candidates = 0;
	for (j = 0; j < nb_candidates; j++) {
		a = candidates[j];
		b = list_of_edges[a];
		Combi.k2ij_lint(b, x, y, nb_points);
		
		if (v[x] < 2 && v[y] < 2) {
			good_candidates[nb_good_candidates++] = a;
		}
	} // next j
	
	FREE_int(v);
}

int colored_graph::is_cycle(
		int nb_e, long int *edges,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, a, b, x, y;
	int *v;
	combinatorics::other_combinatorics::combinatorics_domain Combi;

	if (f_v) {
		cout << "colored_graph::is_cycle" << endl;
	}
	v = NEW_int(nb_points);
	Int_vec_zero(v, nb_points);
	
	for (i = 0; i < nb_e; i++) {
		a = edges[i];
		b = list_of_edges[a];
		Combi.k2ij(b, x, y, nb_points);
		v[x]++;
		v[y]++;
	}

	//ret = true;
	for (i = 0; i < nb_points; i++) {
		if (v[i] != 0 && v[i] != 2) {
			//ret = false;
			break;
		}
	}
	

	FREE_int(v);	
	if (f_v) {
		cout << "colored_graph::is_cycle done" << endl;
	}
	return true;
}



void colored_graph::find_subgraph_E6(
		std::vector<std::vector<int> > &Solutions,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	miscellaneous::data_structures::string_tools ST;

	if (f_v) {
		cout << "colored_graph::find_subgraph_E6" << endl;
	}
	if (f_v) {
		cout << "colored_graph::find_subgraph_E6 "
				"nb_points = " << nb_points << endl;
	}

	int E6[6];
	int *N0;
	int *M0;
	int sz_N0;
	int sz_M0;
	int i0, i1, i2, i3, i4, i5, i, j, a, b, cnt;
	int S[36];
	int T[] = {
			0,1,1,1,0,0,
			1,0,0,0,1,0,
			1,0,0,0,0,1,
			1,0,0,0,0,0,
			0,1,0,0,0,0,
			0,0,1,0,0,0 };

	N0 = NEW_int(nb_points);
	M0 = NEW_int(nb_points);

	cnt = 0;

	for (i0 = 0; i0 < nb_points; i0++) {
		E6[0] = i0;

		// compute neighbors and non-neighbors of the first chosen vertex:
		sz_N0 = 0;
		sz_M0 = 0;
		for (j = 0; j < nb_points; j++) {
			if (j == i0) {
				continue;
			}
			if (is_adjacent(i0, j)) {
				N0[sz_N0++] = j;
			}
			else {
				M0[sz_M0++] = j;
			}
		}

		// choose the next three, adjacent to the first:

		for (i1 = 0; i1 < sz_N0; i1++) {
			E6[1] = N0[i1];
			for (i2 = 0; i2 < sz_N0; i2++) {
				if (i2 == i1) {
					continue;
				}
				if (is_adjacent(N0[i2], N0[i1])) {
					continue;
				}
				E6[2] = N0[i2];
				for (i3 = 0; i3 < sz_N0; i3++) {
					if (i3 == i1) {
						continue;
					}
					if (i3 == i2) {
						continue;
					}
					if (is_adjacent(N0[i3], N0[i1])) {
						continue;
					}
					if (is_adjacent(N0[i3], N0[i2])) {
						continue;
					}
					E6[3] = N0[i3];


					for (i4 = 0; i4 < sz_M0; i4++) {
						if (!is_adjacent(M0[i4], E6[1])) {
							continue;
						}
						if (is_adjacent(M0[i4], E6[2])) {
							continue;
						}
						if (is_adjacent(M0[i4], E6[3])) {
							continue;
						}
						E6[4] = M0[i4];

						for (i5 = 0; i5 < sz_M0; i5++) {
							if (i5 == i4) {
								continue;
							}
							if (!is_adjacent(M0[i5], E6[2])) {
								continue;
							}
							if (is_adjacent(M0[i5], E6[1])) {
								continue;
							}
							if (is_adjacent(M0[i5], E6[3])) {
								continue;
							}
							if (is_adjacent(M0[i5], M0[i4])) {
								continue;
							}
							E6[5] = M0[i5];

							Int_vec_zero(S, 36);
							for (i = 0; i < 6; i++) {
								a = E6[i];
								for (j = 0; j < 6; j++) {
									b = E6[j];
									if (is_adjacent(a, b)) {
										S[i * 6 + j] = 1;
									}
								}
							}

							std::vector<int> sol;

							for (i = 0; i < 6; i++) {
								sol.push_back(E6[i]);
							}

							Solutions.push_back(sol);



							cnt++;
							if (f_v) {
								cout << "solution " << cnt << " : ";
								Int_vec_print(cout, E6, 6);
								cout << endl;
							}
							//Int_matrix_print(S, 6, 6);
							//cout << endl;

							for (i = 0; i < 36; i++) {
								if (S[i] != T[i]) {
									cout << "colored_graph::find_subgraph_E6 solution is not correct" << endl;
									Int_matrix_print(S, 6, 6);
									cout << endl;
									exit(1);
								}
							}

							//exit(1);
						}
					}

				}
			}
		}

	}

	if (f_v) {
		cout << "colored_graph::find_subgraph_E6 done" << endl;
	}
}


void colored_graph::find_subgraph_An(
		int n,
		std::vector<std::vector<int> > &Solutions,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	miscellaneous::data_structures::string_tools ST;

	if (f_v) {
		cout << "colored_graph::find_subgraph_An" << endl;
	}
	if (f_v) {
		cout << "colored_graph::find_subgraph_An "
				"n = " << n
				<< ", nb_points = " << nb_points
				<< endl;
	}

	int i, a, b;
	int *T;

	T = NEW_int(n * n);
	Int_vec_zero(T, n * n);
	for (i = 0; i < n - 1; i++) {
		a = i;
		b = i + 1;
		T[a * n + b] = T[b * n + a] = 1;
	}

	vector<int> Candidates;

	for (i = 0; i < nb_points; i++) {
		Candidates.push_back(i);
	}

	int current_depth = 0;
	int *subgraph;

	subgraph = NEW_int(n);

	find_subgraph_An_recursion(
			n,
			T,
			Candidates,
			Solutions,
			current_depth, subgraph,
			verbose_level);

	FREE_int(subgraph);
	FREE_int(T);
	if (f_v) {
		cout << "colored_graph::find_subgraph_An "
				"number of solutions = " << Solutions.size()
				<< endl;
	}

	if (f_v) {
		cout << "colored_graph::find_subgraph_An done" << endl;
	}
}


void colored_graph::find_subgraph_An_recursion(
		int n,
		int *T,
		std::vector<int> &Candidates,
		std::vector<std::vector<int> > &Solutions,
		int current_depth, int *subgraph,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::find_subgraph_An_recursion" << endl;
	}

	if (current_depth == n) {
		if (f_v) {
			cout << "colored_graph::find_subgraph_An_recursion "
					"current_depth=" << current_depth << " : subgraph = ";
			Int_vec_print(cout, subgraph, current_depth);
			cout << " is solution " << Solutions.size() << endl;

		}
		vector<int> sol;
		int i;

		for (i = 0; i < n; i++) {
			sol.push_back(subgraph[i]);
		}
		Solutions.push_back(sol);
		return;
	}
	int cur;

	for (cur = 0; cur < Candidates.size(); cur++) {

		subgraph[current_depth] = Candidates[cur];

		vector<int> Candidates_reduced;

		int i, j, a, b, c1, c2;

		for (i = 0; i < nb_points; i++) {
			b = i;
			for (j = 0; j <= current_depth; j++) {
				a = subgraph[j];
				if (a == b) {
					if (f_v) {
						cout << "colored_graph::find_subgraph_An_recursion "
								"current_depth=" << current_depth << " : subgraph = ";
						Int_vec_print(cout, subgraph, current_depth + 1);
						cout << ", candidate " << b << " is eliminated because it is contained in the subgraph" << endl;
					}
					break;
				}
				c1 = is_adjacent(a, b);
				c2 = T[j * n + current_depth + 1];
				if (c1 != c2) {
					if (f_v) {
						cout << "colored_graph::find_subgraph_An_recursion "
								"current_depth=" << current_depth << " : subgraph = ";
						Int_vec_print(cout, subgraph, current_depth + 1);
						cout << ", candidate " << b << " is eliminated by comparing it with vertex j=" << j << " which is " << a << " in the subgraph" << endl;
					}
					break;
				}
			}
			if (j == current_depth + 1) {
				if (f_v) {
					cout << "colored_graph::find_subgraph_An_recursion "
							"current_depth=" << current_depth << " : subgraph = ";
					Int_vec_print(cout, subgraph, current_depth + 1);
					cout << ", candidate " << b << " is accepted" << endl;
				}
				Candidates_reduced.push_back(b);
			}

		}

		if (f_v) {
			cout << "colored_graph::find_subgraph_An_recursion "
					"current_depth=" << current_depth << " : subgraph = ";
			Int_vec_print(cout, subgraph, current_depth + 1);
			cout << " : Candidates_reduced=";
			for (j = 0; j < Candidates_reduced.size(); j++) {
				cout << Candidates_reduced[j];
				if (j < Candidates_reduced.size() - 1) {
					cout << ", ";
				}
			}
			cout << endl;

		}

		find_subgraph_An_recursion(
				n,
				T,
				Candidates_reduced,
				Solutions,
				current_depth + 1, subgraph,
				verbose_level);
	}


	if (f_v) {
		cout << "colored_graph::find_subgraph_An_recursion done" << endl;
	}
}



void colored_graph::write_solutions_to_csv_file(
		std::string &fname_sol,
		std::vector<std::vector<unsigned int> >& solutions,
		clique_finder_control *Control,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::write_solutions_to_csv_file" << endl;
	}


	{
		ofstream ost(fname_sol);

		if (f_v) {
			cout << "colored_graph::write_solutions_to_csv_file "
					"fname_sol = " << fname_sol << endl;
		}

		//int user_data_size;
		//long int *user_data; // [user_data_size]

		long int *data;

		data = NEW_lint(user_data_size + Control->target_size);

		ost << "ROW,Cnt,Solution" << endl;

		for (int i = 0; i < solutions.size(); ++i) {
			ost << i << ",";
			ost << i << ",";

			Lint_vec_copy(user_data, data, user_data_size);

			for (int j = 0; j < Control->target_size; j++) {

				if (points) {
					data[user_data_size + j] = points[solutions[i][j]];
					//ost << points[solutions[i][j]];
					//ost << points[solutions[i * Control->target_size + j]];
				}
				else {
					data[user_data_size + j] = solutions[i][j];
					//ost << solutions[i][j];
				}
				//fp_csv << Control->Sol[i * Control->target_size + j];
	#if 0
				if (j < Control->target_size - 1) {
					ost << ",";
				}
	#endif
			}
			string s;

			s = Lint_vec_stringify(data, user_data_size + Control->target_size);
			ost << "\"" + s + "\"";
			ost << endl;
		}
		ost << "END" << endl;


		FREE_lint(data);
	}


	miscellaneous::orbiter_kernel_system::file_io Fio;

	if (f_v) {
		cout << "colored_graph::write_solutions_to_csv_file "
				"written file " << fname_sol
				<< " of size " << Fio.file_size(fname_sol) << endl;
	}


	if (f_v) {
		cout << "colored_graph::write_solutions_to_csv_file done" << endl;
	}

}



void colored_graph::complement(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j;


	if (f_v) {
		cout << "colored_graph::complement" << endl;
		//cout << "nb_points=" << nb_points << endl;
		//print_adjacency_list();
		//Bitvec->print();
	}


	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++) {
			if (is_adjacent(i, j)) {
				if (false) {
					cout << "set_adjacency(" << i << "," << j << ",0)" << endl;
				}
				set_adjacency(i, j, 0);
			}
			else {
				if (false) {
					cout << "set_adjacency(" << i << "," << j << ",1)" << endl;
				}
				set_adjacency(i, j, 1);
			}
		}
	}
	if (f_v) {
		//Bitvec->print();
		//print_adjacency_list();
		cout << "colored_graph::complement done" << endl;
	}
}

int colored_graph::test_SRG_property(
		int &lambda_value,
		int &mu_value,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	if (f_v) {
		cout << "colored_graph::test_SRG_property " << endl;
	}
	if (f_v) {
		cout << "colored_graph::test_SRG_property graph = " << endl;
		print();
	}
	int ret;

	lambda_value = 0;
	mu_value = 0;

	if (test_lambda_property(
			lambda_value,
			verbose_level) &&
			test_mu_property(
						mu_value,
						verbose_level)) {
		ret = true;
		if (f_v) {
			cout << "colored_graph::test_SRG_property "
					"the graph is SRG with lambda = " << lambda_value
					<< " and mu = " << mu_value << endl;
		}
	}
	else {
		if (f_v) {
			cout << "colored_graph::test_SRG_property "
					"the graph is not SRG" << endl;
		}
		lambda_value = 0;
		mu_value = 0;
		ret = false;
	}
	if (f_v) {
		cout << "colored_graph::test_SRG_property ret=" << ret << endl;
	}
	return ret;
}

int colored_graph::test_lambda_property(
		int &lambda_value,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::test_lambda_property" << endl;
	}
	int *Lambda;

	compute_lambda_matrix(Lambda, verbose_level - 2);

	if (f_v) {
		cout << "colored_graph::test_lambda_property" << endl;
		cout << "Lambda:" << endl;
		Int_matrix_print(Lambda, nb_points, nb_points);
	}

	int i, j;

	lambda_value = -1;

	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++) {
			if (!is_adjacent(i, j)) {
				continue;
			}
			if (lambda_value == -1) {
				lambda_value = Lambda[i * nb_points + j];
			}
			else {
				if (Lambda[i * nb_points + j] != lambda_value) {
					FREE_int(Lambda);
					return false;
				}
			}
		}
	}
	FREE_int(Lambda);
	return true;

}

int colored_graph::test_mu_property(
		int &mu_value,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::test_mu_property" << endl;
	}
	int *Mu;

	compute_mu_matrix(Mu, verbose_level - 2);

	if (f_v) {
		cout << "colored_graph::test_mu_property" << endl;
		cout << "Mu:" << endl;
		Int_matrix_print(Mu, nb_points, nb_points);
	}

	int i, j;

	mu_value = -1;

	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++) {
			if (is_adjacent(i, j)) {
				continue;
			}
			if (mu_value == -1) {
				mu_value = Mu[i * nb_points + j];
			}
			else {
				if (Mu[i * nb_points + j] != mu_value) {
					FREE_int(Mu);
					return false;
				}
			}
		}
	}
	FREE_int(Mu);
	return true;

}


int colored_graph::partial_lambda_test(
		int from, int to, int lambda,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::partial_lambda_test" << endl;
	}
	int *Lambda;

	compute_lambda_matrix(Lambda, verbose_level - 2);

	if (f_v) {
		cout << "colored_graph::partial_lambda_test" << endl;
		cout << "Lambda:" << endl;
		Int_matrix_print(Lambda, nb_points, nb_points);
	}

	int i, j;

	for (i = from; i < to; i++) {
		for (j = i + 1; j < to; j++) {
			if (!is_adjacent(i, j)) {
				continue;
			}
			if (Lambda[i * nb_points + j] != lambda) {
				FREE_int(Lambda);
				return false;
			}
		}
		for (j = to; j < nb_points; j++) {
			if (!is_adjacent(i, j)) {
				continue;
			}
			if (Lambda[i * nb_points + j] > lambda) {
				FREE_int(Lambda);
				return false;
			}
		}
	}

	FREE_int(Lambda);
	return true;

}

void colored_graph::compute_lambda_matrix(
		int *&Lambda,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j, k;


	if (f_v) {
		cout << "colored_graph::compute_lambda_matrix" << endl;
	}


	Lambda = NEW_int(nb_points * nb_points);
	Int_vec_zero(Lambda, nb_points * nb_points);

	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++) {
			if (!is_adjacent(i, j)) {
				Lambda[i * nb_points + j] = -1;
				continue;
			}
			for (k = 0; k < nb_points; k++) {
				if (k == i) {
					continue;
				}
				if (k == j) {
					continue;
				}
				if (is_adjacent(i, k) && is_adjacent(k, j)) {
					Lambda[i * nb_points + j]++;
				}
			}
		}
	}

	if (f_v) {
		cout << "colored_graph::compute_lambda_matrix done" << endl;
	}
}

void colored_graph::compute_mu_matrix(
		int *&Mu,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j, k;


	if (f_v) {
		cout << "colored_graph::compute_mu_matrix" << endl;
	}


	Mu = NEW_int(nb_points * nb_points);
	Int_vec_zero(Mu, nb_points * nb_points);

	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++) {
			if (is_adjacent(i, j)) {
				Mu[i * nb_points + j] = -1;
				continue;
			}
			for (k = 0; k < nb_points; k++) {
				if (k == i) {
					continue;
				}
				if (k == j) {
					continue;
				}
				if (is_adjacent(i, k) && is_adjacent(k, j)) {
					Mu[i * nb_points + j]++;
				}
			}
		}
	}

	if (f_v) {
		cout << "colored_graph::compute_mu_matrix done" << endl;
	}
}

int colored_graph::test_automorphism_property(
		int *perm, int degree,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::test_automorphism_property" << endl;
	}
	int f_aut = true;

	if (degree != nb_points) {
		cout << "colored_graph::test_automorphism_property "
				"degree != nb_points" << endl;
		exit(1);
	}

	int i, j, i1, j1, c1, c2;

	for (i = 0; i < nb_points; i++) {
		i1 = perm[i];
		for (j = i + 1; j < nb_points; j++) {
			j1 = perm[j];

			c1 = is_adjacent(i, j);
			c2 = is_adjacent(i1, j1);
			if (c1 != c2) {
				f_aut = false;
				goto the_end;
			}
		}
	}

the_end:

	if (f_v) {
		cout << "colored_graph::test_automorphism_property done" << endl;
	}
	return f_aut;
}

void colored_graph::distance_2(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int i, j, k;
	int *M;


	if (f_v) {
		cout << "colored_graph::distance_2" << endl;
		//cout << "nb_points=" << nb_points << endl;
		//print_adjacency_list();
		//Bitvec->print();
	}


	M = NEW_int(nb_points * nb_points);
	Int_vec_zero(M, nb_points * nb_points);

	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++) {
			if (is_adjacent(i, j)) {
				continue;
			}
			for (k = 0; k < nb_points; k++) {
				if (k == i) {
					continue;
				}
				if (k == j) {
					continue;
				}
				if (is_adjacent(i, k) && is_adjacent(k, j)) {
					if (false) {
						cout << "set_adjacency(" << i << "," << j << ",0)" << endl;
					}
					M[i * nb_points + j] = 1;
					M[j * nb_points + i] = 1;
					break;
				}
			}
		}
	}
	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++) {
			if (M[i * nb_points + j]) {
				if (false) {
					cout << "set_adjacency(" << i << "," << j << ",0)" << endl;
				}
				set_adjacency(i, j, 1);
			}
			else {
				if (false) {
					cout << "set_adjacency(" << i << "," << j << ",1)" << endl;
				}
				set_adjacency(i, j, 0);
			}
		}
	}

	FREE_int(M);

	if (f_v) {
		//Bitvec->print();
		//print_adjacency_list();
		cout << "colored_graph::distance_2 done" << endl;
	}
}

void colored_graph::reorder(
		std::string &perm_label,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::reorder" << endl;
	}

	int *perm;
	int sz;

	Get_int_vector_from_label(perm_label, perm, sz,
			verbose_level);

	int *M;
	int i, j, i0, j0;

	M = NEW_int(nb_points * nb_points);
	Int_vec_zero(M, nb_points * nb_points);

	for (i = 0; i < nb_points; i++) {
		i0 = perm[i];
		for (j = i + 1; j < nb_points; j++) {
			j0 = perm[j];
			if (is_adjacent(i0, j0)) {
				M[i * nb_points + j] = 1;
				M[j * nb_points + i] = 1;
			}
		}
	}

	int k;

	k = 0;
	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++, k++) {

			set_adjacency_k(
					k, M[i * nb_points + j]);
		}
	}


	FREE_int(M);
	if (f_v) {
		cout << "colored_graph::reorder done" << endl;
	}
}

int colored_graph::get_nb_edges(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::get_nb_edges" << endl;
	}
	int i, j, nb_e;

	nb_e = 0;
	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++) {
			if (is_adjacent(i, j)) {
				nb_e++;
			}
		}
	}
	return nb_e;
}

void colored_graph::compute_degree_sequence(
		int *Degree,
		int verbose_level)
// Degree[nb_points] must be allocated already
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::compute_degree_sequence" << endl;
	}

	int i, j;

	Int_vec_zero(Degree, nb_points);

	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++) {
			if (is_adjacent(i, j)) {
				Degree[i]++;
				Degree[j]++;
			}
		}
	}
}

int colored_graph::test_if_regular(
		int &regularity,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::test_if_regular" << endl;
	}
	int *Degree;
	int ret;
	int k, i;

	Degree = NEW_int(nb_points);

	compute_degree_sequence(
			Degree,
			0 /*verbose_level*/);
	if (f_v) {
		cout << "colored_graph::test_if_regular Degree sequence: ";
		Int_vec_print(cout, Degree, nb_points);
		cout << endl;
	}

	if (nb_points < 1) {
		cout << "colored_graph::test_if_regular nb_points < 1" << endl;
		exit(1);
	}

	ret = true;
	k = Degree[0];
	for (i = 1; i < nb_points; i++) {
		if (Degree[i] != k) {
			ret = false;
			break;
		}
	}

	FREE_int(Degree);

	regularity = k;
	return ret;
}



void colored_graph::properties(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::properties" << endl;
	}



	int *Degree;

	Degree = NEW_int(nb_points);

	if (f_v) {
		cout << "colored_graph::properties "
				"before compute_degree_sequence" << endl;
	}
	compute_degree_sequence(Degree, 0 /*verbose_level*/);
	if (f_v) {
		cout << "colored_graph::properties "
				"after compute_degree_sequence" << endl;
	}

	int f_is_regular;
	int regularity;

	if (f_v) {
		cout << "colored_graph::properties "
				"before is_regular" << endl;
	}
	f_is_regular = is_regular(
			Degree,
			regularity,
			0 /*verbose_level*/);
	if (f_v) {
		cout << "colored_graph::properties "
				"after is_regular" << endl;
	}



	if (f_is_regular) {
		cout << "colored_graph::properties "
				"The graph is regular of degree " << regularity << endl;
	}
	else {
		cout << "colored_graph::properties "
				"The graph is NOT regular" << endl;

	}


	int f_is_strongly_regular;
	int k, lambda, mu;

	f_is_strongly_regular = is_strongly_regular(
			k, lambda, mu,
			verbose_level);

	if (f_is_strongly_regular) {
		if (f_v) {
			cout << "colored_graph::properties "
					"is strongly regular with parameters "
					"k=" << k << " lambda=" << lambda << " mu=" << mu << endl;
		}
	}
	else {
		if (f_v) {
			cout << "colored_graph::properties "
					"is NOT strongly regular" << endl;
		}

	}



#if 0
	int i, j;
	Int_vec_zero(Degree, nb_points);

	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++) {
			if (is_adjacent(i, j)) {
				Degree[i]++;
				Degree[j]++;
			}
		}
	}
#endif

#if 0
	miscellaneous::data_structures::tally T;

	T.init(Degree, nb_points, false, 0);
	cout << "Degree type: ";
	T.print_first_tex(true /* f_backwards */);
	cout << endl;
#endif

	FREE_int(Degree);

	if (f_v) {
		cout << "colored_graph::properties done" << endl;
	}
}


int colored_graph::is_regular(
		int *Degree,
		int &regularity,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::is_regular" << endl;
	}
	int f_is_regular;

	miscellaneous::data_structures::tally T;

	T.init(Degree, nb_points, false, 0);
	if (f_v) {
		cout << "colored_graph::is_regular Degree type: ";
		T.print_first_tex(true /* f_backwards */);
		cout << endl;
	}
	if (T.nb_types == 1) {
		f_is_regular = true;
		regularity = T.data[T.sorting_perm_inv[T.type_first[0]]];
	}
	else {
		f_is_regular = false;
	}


	if (f_v) {
		cout << "colored_graph::is_regular done" << endl;
	}
	return f_is_regular;
}

int colored_graph::is_strongly_regular(
		int &k, int &lambda, int &mu,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::is_strongly_regular" << endl;
	}
	int f_is_strongly_regular = true;


	int *A;
	int *A_square;

	compute_A_and_A_square(A, A_square, verbose_level);

	k = -1;
	lambda = -1;
	mu = -1;

	int f_has_k = false;
	int f_has_lambda = false;
	int f_has_mu = false;
	int f_dead = false;

	int i, j;
	int a, a2;

	for (i = 0; i < nb_points; i++) {
		if (f_dead) {
			break;
		}
		for (j = 0; j < nb_points; j++) {
			if (f_dead) {
				break;
			}
			a = A[i * nb_points + j];
			a2 = A_square[i * nb_points + j];
			if (i == j) {
				if (f_has_k) {
					if (a2 != k) {
						f_dead = true;
						if (f_v) {
							cout << "colored_graph::is_strongly_regular "
									"not strongly regular because not regular" << endl;
						}

						break;
					}
				}
				else {
					k = a2;
					f_has_k = true;
				}
			}
			else if (a) {
				if (f_has_lambda) {
					if (a2 != lambda) {
						f_dead = true;
						if (f_v) {
							cout << "colored_graph::is_strongly_regular "
									"not strongly regular because lambda does not exist" << endl;
						}
						break;
					}
				}
				else {
					lambda = a2;
					f_has_lambda = true;
				}

			}
			else {
				if (f_has_mu) {
					if (a2 != mu) {
						f_dead = true;
						if (f_v) {
							cout << "colored_graph::is_strongly_regular "
									"not strongly regular because mu does not exist" << endl;
						}
						break;
					}
				}
				else {
					mu = a2;
					f_has_mu = true;
				}

			}
		}
	}

	if (f_dead) {
		f_is_strongly_regular = false;
	}


	FREE_int(A);
	FREE_int(A_square);

	if (f_v) {
		cout << "colored_graph::is_strongly_regular done" << endl;
	}
	return f_is_strongly_regular;
}

int colored_graph::girth_assuming_vertex_transitive(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::girth_assuming_vertex_transitive" << endl;
	}

	combinatorics::other_combinatorics::girth_finder *GF;

	GF = NEW_OBJECT(combinatorics::other_combinatorics::girth_finder);

	int *Adj;


	compute_A(
			Adj,
			verbose_level - 2);

	if (f_v) {
		cout << "colored_graph::girth_assuming_vertex_transitive "
				"before GF->init_graph_and_find_girth" << endl;
	}
	GF->init_graph_and_find_girth(Adj, nb_points, verbose_level);
	if (f_v) {
		cout << "colored_graph::girth_assuming_vertex_transitive "
				"after GF->init_graph_and_find_girth" << endl;
	}

	int g;

	g = GF->g;

	if (f_v) {
		cout << "colored_graph::girth_assuming_vertex_transitive "
				"found nb_points = " << nb_points << endl;
		cout << "colored_graph::girth_assuming_vertex_transitive "
				"found g = " << g << endl;
		cout << "colored_graph::girth_assuming_vertex_transitive "
				"short cycle = ";
		Int_vec_print(cout, GF->short_cycle, g);
		cout << endl;
	}

	std::vector<std::vector<int> > Cycles;

	GF->find_all_shortest_cycles(Cycles, verbose_level - 1);

	if (f_v) {

		int N;

		N = Cycles.size();
		cout << "colored_graph::girth_assuming_vertex_transitive "
				"number of short cycles found is " << N << endl;
		cout << "The short cycles are:" << endl;

		int i, l, j;
		for (i = 0; i < N; i++) {
			cout << i << " : ";
			l = Cycles[i].size();
			for (j = 0; j < l; j++) {
				cout << Cycles[i][j];
				if (j < l - 1) {
					cout << ", ";
				}
			}
			cout << endl;
		}
	}


	FREE_OBJECT(GF);


	FREE_int(Adj);

	if (f_v) {
		cout << "colored_graph::girth_assuming_vertex_transitive done" << endl;
	}

	return g;
}


void colored_graph::compute_A(
		int *&A,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::compute_A" << endl;
	}
	int i, j;

	A = NEW_int(nb_points * nb_points);

	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++) {
			if (is_adjacent(i, j)) {
				A[i * nb_points + j] = 1;
				A[j * nb_points + i] = 1;
			}
		}
	}

	if (f_v) {
		cout << "colored_graph::compute_A done" << endl;
	}
}


void colored_graph::compute_A_and_A_square(
		int *&A,
		int *&A_square,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::compute_A_and_A_square" << endl;
	}
	int i, j;

	A = NEW_int(nb_points * nb_points);
	A_square = NEW_int(nb_points * nb_points);

	for (i = 0; i < nb_points; i++) {
		for (j = 0; j < nb_points; j++) {
			A[i * nb_points + j] = is_adjacent(i, j);
		}
	}

	int k, c;

	for (i = 0; i < nb_points; i++) {
		for (j = 0; j < nb_points; j++) {
			c = 0;
			for (k = 0; k < nb_points; k++) {
				if (A[i * nb_points + k] && A[k * nb_points + j]) {
					c++;
				}
			}
			A_square[i * nb_points + j] = c;
		}
	}


	if (f_v) {
		cout << "colored_graph::compute_A_and_A_square done" << endl;
	}
}


int colored_graph::test_distinguishing_property(
		long int *set, int sz,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int f_distinguishing = false;
	int *f_code_taken;

	if (f_v) {
		cout << "colored_graph::test_distinguishing_property" << endl;
	}

	int N;
	int i, n;

	N = 1 << sz;

	f_code_taken = NEW_int(N);
	Int_vec_zero(f_code_taken, N);

	for (i = 0; i < nb_points; i++) {
		n = distinguishing_code_wrt_set(set, sz, i);

		if (f_code_taken[n]) {
			goto done;
		}
		f_code_taken[n] = true;
	}
	f_distinguishing = true;

done:
	FREE_int(f_code_taken);

	if (f_v) {
		cout << "colored_graph::test_distinguishing_property done" << endl;
	}
	return f_distinguishing;
}

void colored_graph::all_distinguishing_codes(
		long int *set, int sz,
		int *code,
		int verbose_level)
// code[nb_points], where nb_points = number of vertices
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::all_distinguishing_codes" << endl;
	}

	int i, c;


	for (i = 0; i < nb_points; i++) {
		c = distinguishing_code_wrt_set(set, sz, i);
		code[i] = c;
	}

	if (f_v) {
		cout << "colored_graph::all_distinguishing_codes done" << endl;
	}
}


void colored_graph::distinguishing_code_frequency(
		long int *set, int sz,
		int *frequency, int N,
		int verbose_level)
// frequency[N], where N = 1 << sz
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::distinguishing_code_frequency" << endl;
	}

	int i, n;

	Int_vec_zero(frequency, N);

	for (i = 0; i < nb_points; i++) {
		n = distinguishing_code_wrt_set(set, sz, i);
		frequency[n]++;
	}

	if (f_v) {
		cout << "colored_graph::test_distinguishing_property done" << endl;
	}
}

int colored_graph::distinguishing_code_wrt_set(
		long int *set, int sz, int i)
{
	int n, j, h;

	n = 0;
	for (h = 0; h < sz; h++) {
		n <<= 1;
		j = set[h];
		if (is_adjacent(i, j)) {
			n++;
		}
	}
	return n;

}
void colored_graph::eigenvalues(
		double *&E, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::eigenvalues" << endl;
	}

	int *Adj;
	int i, j;

	Adj = NEW_int(nb_points * nb_points);
	Int_vec_zero(Adj, nb_points * nb_points);
	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++) {
			if (is_adjacent(i, j)) {
				Adj[i * nb_points + j] = 1;
				Adj[j * nb_points + i] = 1;
			}
		}
	}


	E = new double[nb_points];

	if (f_v) {
		cout << "colored_graph::eigenvalue Adj=" << endl;
		Int_matrix_print(Adj, nb_points, nb_points);
	}

	miscellaneous::l1_interfaces::eigen_interface Eigen;

	Eigen.orbiter_eigenvalues(Adj, nb_points, E, verbose_level - 2);

	FREE_int(Adj);

	//delete [] E;

	if (f_v) {
		cout << "colored_graph::eigenvalues done" << endl;
	}
}

void colored_graph::Laplace_eigenvalues(
		double *&L, int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "colored_graph::Laplace_eigenvalues" << endl;
	}

	int *Adj;
	int *D;
	int i, j;

	Adj = NEW_int(nb_points * nb_points);
	D = NEW_int(nb_points);
	Int_vec_zero(Adj, nb_points * nb_points);
	Int_vec_zero(D, nb_points);
	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++) {
			if (is_adjacent(i, j)) {
				D[i]++;
				D[j]++;
				Adj[i * nb_points + j] = -1;
				Adj[j * nb_points + i] = -1;
			}
		}
	}
	for (i = 0; i < nb_points; i++) {
		Adj[i * nb_points + i] = D[i];
	}

	if (f_v) {
		cout << "colored_graph::Laplace_eigenvalue Adj=" << endl;
		Int_matrix_print(Adj, nb_points, nb_points);
	}

	L = new double[nb_points];

	miscellaneous::l1_interfaces::eigen_interface Eigen;

	Eigen.orbiter_eigenvalues(Adj, nb_points, L, verbose_level - 2);

	FREE_int(Adj);
	FREE_int(D);

	//delete [] L;

	if (f_v) {
		cout << "colored_graph::Laplace_eigenvalues done" << endl;
	}
}


void colored_graph::distance_from_vertex(
		int given_vertex,
		int *&Distance,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::distance_from_vertex" << endl;
	}
	if (f_v) {
		cout << "colored_graph::distance_from_vertex given_vertex = " << given_vertex << endl;
	}

	Distance = NEW_int(nb_points);
	Int_vec_mone(Distance, nb_points);

	int len, a, b, j;
	int *Q;

	Q = NEW_int(nb_points);

	Distance[given_vertex] = 0;

	Q[0] = given_vertex;
	len = 1;

	while (len) {
		a = Q[0];
		for (j = 1; j < len; j++) {
			Q[j - 1] = Q[j];
		}
		len--;
		for (b = 0; b < nb_points; b++) {
			if (a == b) {
				continue;
			}
			if (Distance[b] >= 0) {
				continue;
			}
			if (!is_adjacent(a, b)) {
				continue;
			}
			Q[len++] = b;
			Distance[b] = Distance[a] + 1;
		}
	}

	FREE_int(Q);
	if (f_v) {
		cout << "colored_graph::distance_from_vertex done" << endl;
	}
}

void colored_graph::create_distance_poset(
		int given_vertex,
		layer1_foundations::combinatorics::graph_theory::distance_information *&Distance_information,
		miscellaneous::data_structures::set_of_sets *&SoS,
		layer1_foundations::combinatorics::graph_theory::layered_graph *&Layered_graph,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::create_distance_poset" << endl;
	}

	int *Distance;

	if (f_v) {
		cout << "colored_graph::create_distance_poset "
				"before distance_from_vertex" << endl;
	}
	distance_from_vertex(
			given_vertex,
			Distance,
			verbose_level - 2);
	if (f_v) {
		cout << "colored_graph::create_distance_poset "
				"after distance_from_vertex" << endl;
	}


	if (f_v) {
		cout << "colored_graph::create_distance_poset Distance = ";
		Int_vec_print(cout, Distance, nb_points);
		cout << endl;
	}

	miscellaneous::data_structures::tally *Tally;

	Tally = NEW_OBJECT(miscellaneous::data_structures::tally);

	Tally->init(
			Distance,
			nb_points,
			false /* f_second */,
			0 /* verbose_level */);

	//miscellaneous::data_structures::set_of_sets *SoS;
	int *types;
	int nb_types;

	SoS = Tally->get_set_partition_and_types(
			types, nb_types, verbose_level);

	if (f_v) {
		cout << "colored_graph::create_distance_poset SoS=" << endl;
		SoS->print();
	}

	SoS->sort();

	if (f_v) {
		cout << "colored_graph::create_distance_poset after sorting: SoS=" << endl;
		SoS->print();
	}

	//layer1_foundations::combinatorics::graph_theory::distance_information *Distance_information;

	Distance_information = NEW_OBJECT(layer1_foundations::combinatorics::graph_theory::distance_information);

	if (f_v) {
		cout << "colored_graph::create_distance_poset "
				"before Distance_information->init_SoS" << endl;
	}
	Distance_information->init_SoS(SoS, nb_points, verbose_level);
	if (f_v) {
		cout << "colored_graph::create_distance_poset "
				"after Distance_information->init_SoS" << endl;
	}

	//layer1_foundations::combinatorics::graph_theory::layered_graph *Layered_graph;


	if (f_v) {
		cout << "colored_graph::create_distance_poset "
				"before create_layered_graph" << endl;
	}
	Layered_graph = create_layered_graph(Distance_information, SoS, verbose_level - 2);
	if (f_v) {
		cout << "colored_graph::create_distance_poset "
				"after create_layered_graph" << endl;
	}




	FREE_OBJECT(Tally);
	//FREE_OBJECT(SoS);
	FREE_int(types);
	FREE_int(Distance);

	if (f_v) {
		cout << "colored_graph::create_distance_poset done" << endl;
	}
}



void colored_graph::create_distance_poset_and_equitable_partition(
		int given_vertex,
		layer1_foundations::combinatorics::graph_theory::distance_information *&Distance_information,
		layer1_foundations::combinatorics::graph_theory::layered_graph *&Layered_graph,
		miscellaneous::data_structures::set_partition *&Set_partition,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::create_distance_poset_and_equitable_partition" << endl;
	}


	miscellaneous::data_structures::set_of_sets *SoS;

	create_distance_poset(
			given_vertex,
			Distance_information,
			SoS,
			Layered_graph,
			verbose_level);


	if (f_v) {
		cout << "colored_graph::create_distance_poset_and_equitable_partition "
				"SoS->underlying_set_size = " << SoS->underlying_set_size << endl;
	}


	Set_partition = NEW_OBJECT(miscellaneous::data_structures::set_partition);

	Set_partition->init_SoS(
				SoS,
				verbose_level);

	int *ABC_by_layer;
	int nb_layers;
	int *NABC_last_layer;
	int nb_types;
	miscellaneous::data_structures::tally_vector_data *T;


	if (!Layered_graph->test_if_almost_distance_regular(
			ABC_by_layer, nb_layers,
			NABC_last_layer, nb_types,
			T,
			verbose_level)) {
		cout << "colored_graph::create_distance_poset_and_equitable_partition not almost distance regular" << endl;
		exit(1);
	}

	// we are assuming that the graph is vertex transitive
	// ABC_by_layer[(nb_layers - 1) * 3]
	// NABC_last_layer[nb_types * 4]
	// T[nb_layers]


	Set_partition->split_last_class(&T[nb_layers - 1], verbose_level);


	if (f_v) {
		cout << "colored_graph::create_distance_poset_and_equitable_partition "
				"The refined partition is: " << endl;
		Set_partition->print();
	}

	FREE_OBJECT(SoS);
	FREE_int(ABC_by_layer);
	FREE_int(NABC_last_layer);
	FREE_OBJECTS(T);





	if (f_v) {
		cout << "colored_graph::create_distance_poset done" << endl;
	}
}



void colored_graph::partition_types(
		miscellaneous::data_structures::set_partition *Set_partition,
		int *&Types, int &nb_rows, int &nb_cols,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::partition_types" << endl;
	}

	int nb_classes;
	int N;

	if (f_v) {
		cout << "colored_graph::partition_types Set_partition:" << endl;
		Set_partition->print();
	}

	nb_classes = Set_partition->nb_classes;
	N = Set_partition->underlying_set_size;

	nb_rows = N;
	nb_cols = nb_classes;

	if (f_v) {
		cout << "colored_graph::partition_types Set_partition->underlying_set_size="
				<< Set_partition->underlying_set_size << endl;
		cout << "colored_graph::partition_types N=" << N << endl;
		cout << "colored_graph::partition_types nb_classes=" << nb_classes << endl;
		cout << "colored_graph::partition_types nb_points=" << nb_points << endl;
	}
	if (N != nb_points) {
		cout << "colored_graph::partition_types N != nb_points" << endl;
		cout << "colored_graph::partition_types N=" << N << endl;
		cout << "colored_graph::partition_types nb_classes=" << nb_classes << endl;
		cout << "colored_graph::partition_types nb_points=" << nb_points << endl;
		exit(1);
	}

	Types = NEW_int(N * nb_classes);
	Int_vec_zero(Types, N * nb_classes);

	int i, h, j;
	int a, b;

	for (i = 0; i < N; i++) {
		a = Set_partition->perm[i];
		for (h = 0; h < nb_points; h++) {
			if (is_adjacent(a, h)) {
				b = Set_partition->perm_inv[h];
				j = Set_partition->class_index[b];
				Types[i * nb_classes + j]++;
			}
		}
	}

	if (f_v) {
		cout << "colored_graph::partition_types done" << endl;
	}
}


layer1_foundations::combinatorics::graph_theory::layered_graph
	*colored_graph::create_layered_graph(
			layer1_foundations::combinatorics::graph_theory::distance_information *Distance_information,
			miscellaneous::data_structures::set_of_sets *SoS,
			int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::create_layered_graph" << endl;
	}

	layer1_foundations::combinatorics::graph_theory::layered_graph *Layered_graph;


	Layered_graph = NEW_OBJECT(layer1_foundations::combinatorics::graph_theory::layered_graph);




	if (f_v) {
		cout << "colored_graph::create_layered_graph "
				"before Layered_graph->init" << endl;
	}
	Layered_graph->init(
			Distance_information->Set_partition->nb_classes,
			Distance_information->Set_partition->Class_size,
			fname_base,
			verbose_level - 2);
	if (f_v) {
		cout << "colored_graph::create_layered_graph "
				"after Layered_graph->init" << endl;
	}

	int l, n;
	int a;

	for (l = 0; l < Distance_information->Set_partition->nb_classes; l++) {
		for (n = 0; n < Distance_information->Set_partition->Class_size[l]; n++) {
			a = SoS->Sets[l][n];
			Layered_graph->L[l].Nodes[n].f_has_data1 = true;
			Layered_graph->L[l].Nodes[n].data1 = a;

			if (false) {
				cout << "layer " << l << " node " << n << " has vertex label = " << a << endl;
			}
		}
	}



	if (f_v) {
		cout << "colored_graph::create_layered_graph "
				"adding edges" << endl;
	}

	int b;
	int location, l2, n2;


	for (l = 0; l < Distance_information->Set_partition->nb_classes; l++) {
		for (n = 0; n < Distance_information->Set_partition->Class_size[l]; n++) {

			a = Layered_graph->L[l].Nodes[n].data1;
			//a = SoS->Sets[l][n];

			for (b = a + 1; b < nb_points; b++) {

				if (!is_adjacent(a, b)) {
					continue;
				}

				//cout << "adding edge " << a << " - " << b << endl;

				location = Distance_information->Set_partition->perm_inv[b];
				l2 = Distance_information->Set_partition->class_index[location];
				n2 = location - Distance_information->Set_partition->Fst[l2];

				if (false) {
					cout << "adding edge " << a << " - " << b << " : "
							<< l << " " << n << " " << l2 << " " << n2 << endl;
				}
				Layered_graph->add_edge(
						l, n, l2, n2, 0 /* edge_color */,
						0 /* verbose_level */);


			}

		}
	}

	if (f_v) {
		cout << "colored_graph::create_layered_graph done" << endl;
	}

	return Layered_graph;
}

void colored_graph::test_if_distance_regular_assuming_vertex_transitive(
		int vertex,
		int &f_drg,
		int *&ABC_by_layer, int &nb_layers,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::test_if_distance_regular_assuming_vertex_transitive" << endl;
		cout << "colored_graph::test_if_distance_regular_assuming_vertex_transitive vertex = " << vertex << endl;
	}

	int given_vertex = vertex;

	layer1_foundations::combinatorics::graph_theory::distance_information *Distance_information;
	layer1_foundations::combinatorics::graph_theory::layered_graph *Layered_graph;
	miscellaneous::data_structures::set_of_sets *SoS;

	if (f_v) {
		cout << "colored_graph::test_if_distance_regular_assuming_vertex_transitive "
				"before create_distance_poset" << endl;
	}
	create_distance_poset(
			given_vertex,
			Distance_information,
			SoS,
			Layered_graph,
			verbose_level);
	if (f_v) {
		cout << "colored_graph::test_if_distance_regular_assuming_vertex_transitive "
				"after create_distance_poset" << endl;
	}

	FREE_OBJECT(SoS);



	if (f_v) {
		cout << "colored_graph::test_if_distance_regular_assuming_vertex_transitive "
				"before Layered_graph->test_if_distance_regular" << endl;
	}

	f_drg = Layered_graph->test_if_distance_regular(
			ABC_by_layer,
			verbose_level);

	if (f_v) {
		cout << "colored_graph::test_if_distance_regular_assuming_vertex_transitive "
				"after Layered_graph->test_if_distance_regular" << endl;
	}

	nb_layers = Layered_graph->nb_layers;

	if (f_drg) {
		cout << "colored_graph::test_if_distance_regular_assuming_vertex_transitive "
				"The graph is distance regular" << endl;

		cout << "colored_graph::test_if_distance_regular_assuming_vertex_transitive "
				"nb_layers = " << Layered_graph->nb_layers << endl;
		cout << "colored_graph::test_if_distance_regular_assuming_vertex_transitive "
				"ABC_by_layer:" << endl;
		Int_matrix_print(ABC_by_layer, Layered_graph->nb_layers, 3);

	}
	else {
		cout << "colored_graph::test_if_distance_regular_assuming_vertex_transitive "
				"The graph is *not* distance regular" << endl;
	}
	//cout << "f_drg = " << f_drg << endl;

	FREE_OBJECT(Layered_graph);
	FREE_OBJECT(Distance_information);

	if (f_v) {
		cout << "colored_graph::test_if_distance_regular_assuming_vertex_transitive" << endl;
	}

}




void colored_graph::test_if_almost_distance_regular_assuming_vertex_transitive(
		int vertex,
		int &f_almost_drg,
		int *&ABC_by_layer, int &nb_layers,
		int *&NABC_last_layer, int &nb_types,
		miscellaneous::data_structures::tally_vector_data *&T,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::test_if_almost_distance_regular_assuming_vertex_transitive" << endl;
		cout << "colored_graph::test_if_almost_distance_regular_assuming_vertex_transitive vertex = " << vertex << endl;
	}

	int given_vertex = vertex;

	layer1_foundations::combinatorics::graph_theory::distance_information *Distance_information;
	layer1_foundations::combinatorics::graph_theory::layered_graph *Layered_graph;
	miscellaneous::data_structures::set_of_sets *SoS;

	if (f_v) {
		cout << "colored_graph::test_if_almost_distance_regular_assuming_vertex_transitive "
				"before create_distance_poset" << endl;
	}
	create_distance_poset(
			given_vertex,
			Distance_information,
			SoS,
			Layered_graph,
			verbose_level);
	if (f_v) {
		cout << "colored_graph::test_if_almost_distance_regular_assuming_vertex_transitive "
				"after create_distance_poset" << endl;
	}

	FREE_OBJECT(SoS);



	if (f_v) {
		cout << "colored_graph::test_if_almost_distance_regular_assuming_vertex_transitive "
				"before Layered_graph->test_if_almost_distance_regular" << endl;
	}

	f_almost_drg = Layered_graph->test_if_almost_distance_regular(
			ABC_by_layer, nb_layers,
			NABC_last_layer, nb_types,
			T,
			verbose_level);

	if (f_v) {
		cout << "colored_graph::test_if_almost_distance_regular_assuming_vertex_transitive "
				"after Layered_graph->test_if_almost_distance_regular" << endl;
	}

	nb_layers = Layered_graph->nb_layers;

	if (f_almost_drg) {
		cout << "colored_graph::test_if_almost_distance_regular_assuming_vertex_transitive "
				"The graph is almost distance regular" << endl;

		cout << "colored_graph::test_if_almost_distance_regular_assuming_vertex_transitive "
				"nb_layers = " << Layered_graph->nb_layers << endl;
		cout << "colored_graph::test_if_almost_distance_regular_assuming_vertex_transitive "
				"ABC_by_layer:" << endl;
		Int_matrix_print(ABC_by_layer, Layered_graph->nb_layers - 1, 3);
		cout << "colored_graph::test_if_almost_distance_regular_assuming_vertex_transitive "
				"NABC_last_layer:" << endl;
		Int_matrix_print(NABC_last_layer, nb_types, 4);

	}
	else {
		cout << "colored_graph::test_if_almost_distance_regular_assuming_vertex_transitive "
				"The graph is *not* almost distance regular" << endl;
	}
	//cout << "f_drg = " << f_drg << endl;

	FREE_OBJECT(Layered_graph);
	FREE_OBJECT(Distance_information);

	if (f_v) {
		cout << "colored_graph::test_if_almost_distance_regular_assuming_vertex_transitive" << endl;
	}

}

#if 0
void colored_graph::create_distance_poset_and_equitable_partition(
		int vertex,
		layer1_foundations::combinatorics::graph_theory::distance_information *&Distance_information,
		layer1_foundations::combinatorics::graph_theory::layered_graph *&Layered_graph,
		miscellaneous::data_structures::set_partition *&Set_partition,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::create_distance_poset_and_equitable_partition" << endl;
		cout << "colored_graph::create_distance_poset_and_equitable_partition vertex = " << vertex << endl;
	}

	int given_vertex = vertex;


	if (f_v) {
		cout << "colored_graph::create_distance_poset_and_equitable_partition "
				"before create_distance_poset_and_equitable_partition" << endl;
	}
	create_distance_poset_and_equitable_partition(
			given_vertex,
			Distance_information,
			Layered_graph,
			Set_partition,
			verbose_level);
	if (f_v) {
		cout << "colored_graph::create_distance_poset_and_equitable_partition "
				"after create_distance_poset_and_equitable_partition" << endl;
	}

	//FREE_OBJECT(Distance_information);
	//FREE_OBJECT(Layered_graph);
	//FREE_OBJECT(Set_partition);

	if (f_v) {
		cout << "colored_graph::create_distance_poset_and_equitable_partition" << endl;
	}

}
#endif


int colored_graph::is_equal(
		colored_graph *CG2,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);


	if (f_v) {
		cout << "colored_graph::is_equal" << endl;
		cout << "nb_points=" << nb_points << endl;
	}

	int f_equal = true;


	if (CG2->nb_points != nb_points) {
		return false;
	}

	int i, j;

	for (i = 0; i < nb_points; i++) {
		for (j = i + 1; j < nb_points; j++) {
			if (is_adjacent(i, j) != CG2->is_adjacent(i, j)) {
				if (f_v) {
					cout << "colored_graph::is_equal adjacency "
							"differs in position i=" << i << " j=" << j << endl;
				}
				f_equal = false;
				break;
			}
		}
		if (!f_equal) {
			break;
		}
	}

	return f_equal;
}






}}}}


