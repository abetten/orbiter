/*
 * spreads.h
 *
 *  Created on: May 25, 2021
 *      Author: betten
 */

#ifndef SRC_LIB_TOP_LEVEL_SPREADS_SPREADS_H_
#define SRC_LIB_TOP_LEVEL_SPREADS_SPREADS_H_


namespace orbiter {
namespace layer5_applications {
namespace spreads {


// #############################################################################
// recoordinatize.cpp
// #############################################################################

//! three skew lines in PG(3,q), used to classify spreads


class recoordinatize {
public:

	geometry::other_geometry::three_skew_subspaces *Three_skew_subspaces;


	actions::action *A;
		// PGGL(n,q)
	actions::action *A2;
		// action of A on grassmannian
		// of k-subspaces of V(n,q)
	int f_projective;
	int f_semilinear;
	int (*check_function_incremental)(
			int len, long int *S,
		void *check_function_incremental_data,
		int verbose_level);
	void *check_function_incremental_data;

	//std::string fname_live_points;

	int *transform; // [n * n + 1]
	int *Elt; // [A->elt_size_in_int]

	// initialized in compute_starter():
	//long int starter_j1, starter_j2, starter_j3;

	actions::action *A0;
		// PGGL(k,q)
	actions::action *A0_linear;
		// PGL(k,q), needed for compute_live_points
	data_structures_groups::vector_ge *gens2;

	long int *live_points;
	int nb_live_points;


	recoordinatize();
	~recoordinatize();
	void init(
			geometry::other_geometry::three_skew_subspaces *Three_skew_subspaces,
			actions::action *A, actions::action *A2,
		int f_projective, int f_semilinear,
		int (*check_function_incremental)(
				int len,
				long int *S, void *data, int verbose_level),
		void *check_function_incremental_data,
		int verbose_level);
	void do_recoordinatize(
			long int i1, long int i2, long int i3,
			int verbose_level);
	void compute_starter(
			long int *&S, int &size,
			groups::strong_generators *&Strong_gens,
			int verbose_level);
	void stabilizer_of_first_three(
			groups::strong_generators *&Strong_gens,
		int verbose_level);
	void compute_live_points(
			int verbose_level);
	void compute_live_points_low_level(
			long int *&live_points,
		int &nb_live_points, int verbose_level);
	int apply_test(
			long int *set, int sz, int verbose_level);

};





// #############################################################################
// spread_classify_description.cpp
// #############################################################################



//! parameters for the classification algorithm of spreads


class spread_classify_description {
public:

	// TABLES/spread_classify.tex

	int f_projective_space;
	std::string projective_space_label;

	int f_starter_size;
	int starter_size;

	int f_k;
	int k;

	int f_poset_classification_control;
	std::string poset_classification_control_label;

	int f_poset_classification_control_pointer;
	layer4_classification::poset_classification::poset_classification_control *Control;

	int f_output_prefix;
	std::string output_prefix;

	int f_recoordinatize;

	spread_classify_description();
	~spread_classify_description();
	int read_arguments(
			int argc, std::string *argv,
		int verbose_level);
	void print();

};


// #############################################################################
// spread_classify.cpp
// #############################################################################



//! to classify spreads of PG(k-1,q) in PG(n-1,q) where k divides n


class spread_classify {
public:

	spread_classify_description *Descr;
	geometry::finite_geometries::spread_domain *SD;

	projective_geometry::projective_space_with_action *PA;
	groups::strong_generators *Strong_gens;

	algebra::basic_algebra::matrix_group *Mtx;

	long int block_size;
		// = r = {k choose 1}_q,
		// used in spread_lifting.spp


	int starter_size;
	int target_size; // = SD->spread_size


	actions::action *A;
		// PGGL(n,q)
	actions::action *A2;
		// action of A on grassmannian
		// of k-subspaces of V(n,q)
	induced_actions::action_on_grassmannian *AG;

	recoordinatize *R;
	layer4_classification::poset_classification::classification_base_case *Base_case;

	// if f_recoordinatize is true:
	long int *Starter;
	int Starter_size;
	groups::strong_generators *Starter_Strong_gens;

	layer4_classification::poset_classification::poset_classification_control *Control;
	layer3_group_actions::combinatorics_with_groups::poset_with_group_action *Poset;
	layer4_classification::poset_classification::poset_classification *gen;

	std::string prefix;

	apps_geometry::singer_cycle *Sing;
		// not used (commented out)

	long int Nb;
		// Combi.generalized_binomial(n, k, q);
		// or R->nb_live_points if f_recoordinatize


	layer4_classification::isomorph::isomorph_worker *Isomorph_worker;



	spread_classify();
	~spread_classify();
	void init_basic(
			spread_classify_description *Descr,
			int verbose_level);
	void init(
			spreads::spread_classify_description *Descr,
			geometry::finite_geometries::spread_domain *SD,
			projective_geometry::projective_space_with_action *PA,
			int verbose_level);
	void init2(
			int verbose_level);
	void classify_partial_spreads(
			int verbose_level);
	void lifting(
			int orbit_at_level, int level_of_candidates_file,
			int f_lexorder_test, int f_eliminate_graphs_if_possible,
			int &nb_vertices,
			combinatorics::solvers::diophant *&Dio,
			long int *&col_labels,
			int &f_ruled_out,
			int verbose_level);
	miscellaneous::data_structures::orbiter_data_file *read_orbiter_file(
			std::string &prefix,
			int level,
			int verbose_level);
	void setup_lifting(
			data_structures_groups::orbit_rep *R,
			std::string &output_prefix,
			combinatorics::solvers::diophant *&Dio, long int *&col_labels,
			int &f_ruled_out,
			int verbose_level);


	// spread_classify2.cpp
	void print_isomorphism_type(
			layer4_classification::isomorph::isomorph *Iso,
		int iso_cnt, groups::sims *Stab, groups::schreier &Orb,
		long int *data, int verbose_level);
		// called from callback_print_isomorphism_type()
	void print_isomorphism_type2(
			layer4_classification::isomorph::isomorph *Iso,
			std::ostream &ost,
			int iso_cnt, groups::sims *Stab, groups::schreier &Orb,
			long int *data, int verbose_level);
	void save_klein_invariants(
			char *prefix,
		int iso_cnt,
		long int *data, int data_size, int verbose_level);
	void klein(
		int iso_cnt,
		long int *data, int data_size,
		miscellaneous::data_structures::tally *&C,
		int verbose_level);
	void report2(
			layer4_classification::isomorph::isomorph &Iso, int verbose_level);
	void report3(
			layer4_classification::isomorph::isomorph &Iso,
			std::ostream &ost, int verbose_level);
	void all_cooperstein_thas_quotients(
			layer4_classification::isomorph::isomorph &Iso, int verbose_level);
	void cooperstein_thas_quotients(
			layer4_classification::isomorph::isomorph &Iso, std::ofstream &f,
		int h, int &cnt, int verbose_level);
	void orbit_info_short(
			std::ostream &ost,
			layer4_classification::isomorph::isomorph &Iso,
			int h, int verbose_level);
	void report_stabilizer(
			layer4_classification::isomorph::isomorph &Iso,
			std::ostream &ost, int orbit,
		int verbose_level);
};


// #############################################################################
// spread_create_description.cpp
// #############################################################################

//! to describe the construction of a known spread from the command line

class spread_create_description {

public:

	// TABLES/spread_create.tex

	int f_kernel_field;
	std::string kernel_field_label;

	int f_group;
	std::string group_label;

	int f_group_on_subspaces;
	std::string group_on_subspaces_label;

	int f_k;
	int k;

	int f_catalogue;
	int iso;

	int f_family;
	std::string family_name;

	int f_spread_set;
	std::string spread_set_label;
	std::string spread_set_label_tex;
	std::string spread_set_data;

	int f_transform;
	std::vector<std::string> transform_text;
	std::vector<int> transform_f_inv;



	spread_create_description();
	~spread_create_description();
	int read_arguments(
			int argc, std::string *argv,
		int verbose_level);
	void print();
};

// #############################################################################
// spread_create.cpp
// #############################################################################

//! to create a known spread using a description from class spread_create_description



class spread_create {

public:
	spread_create_description *Descr;

	std::string prefix;
	std::string label_txt;
	std::string label_tex;

	groups::any_group *G;
	groups::any_group *G_on_subspaces;

	int q;
	algebra::field_theory::finite_field *F;
	int k;

	int f_semilinear;

	actions::action *A;
	int degree;


	// grassmann object with (n,k) = (2*k, k)
	geometry::projective_geometry::grassmann *Grass;


	// maybe this should become its own class:

	// the actual spread, as vector of ranks of subspaces:
	long int *set;
	int sz;

	// the automorphism group, if known:
	int f_has_group;
	groups::strong_generators *Sg;


	// end


	// the Andre construction of the associated translation plane:

	geometry::finite_geometries::andre_construction *Andre;



	spread_create();
	~spread_create();
	void init(
			spread_create_description *Descr,
			int verbose_level);
	void apply_transformations(
			std::vector<std::string> transform_coeffs,
			std::vector<int> f_inverse_transform,
			int verbose_level);
};







// #############################################################################
// spread_lifting.cpp
// #############################################################################

//! creates spreads from partial spreads using class exact_cover


class spread_lifting {
public:

	spread_classify *S;
	data_structures_groups::orbit_rep *R;
	std::string output_prefix;

	//long int *starter; // = R->rep
	//int starter_size; // = R->level
	//int starter_case_number; // = R->orbit_at_level
	//int starter_number_of_cases; // = R->nb_cases

	//long int *candidates; // = R->candidates
	//int nb_candidates;  // = R->nb_candidates

	//groups::strong_generators *Strong_gens; // = R->Strong_gens

	int f_lex;



	long int *points_covered_by_starter;
		// [nb_points_covered_by_starter]
	int nb_points_covered_by_starter;

	int nb_free_points;
	long int *free_point_list; // [nb_free_points]
	long int *point_idx; // [nb_points_total]
		// point_idx[i] = index of a point in free_point_list
		// or -1 if the point is in points_covered_by_starter


	int nb_colors;
	int *colors; // [nb_colors]


	int nb_needed;


	long int *reduced_candidates;
	int nb_reduced_candidates;

	int nb_cols;
	int *col_color; // [nb_cols]
	long int *col_labels; // [nb_cols]

	spread_lifting();
	~spread_lifting();
	void init(
			spread_classify *S,
			data_structures_groups::orbit_rep *R,
		std::string &output_prefix,
		int f_lex,
		int verbose_level);
	void compute_points_covered_by_starter(
		int verbose_level);
	void prepare_free_points(
		int verbose_level);
	void print_free_points();
	void compute_colors(
			int &f_ruled_out, int verbose_level);
	void reduce_candidates(
			int verbose_level);
	combinatorics::solvers::diophant *create_system(
			int verbose_level);
	int is_e1_vector(
			int *v);
	int is_zero_vector(
			int *v);
	void create_graph(
			miscellaneous::data_structures::bitvector *Adj,
			int verbose_level);
	void create_dummy_graph(
			int verbose_level);

};


// #############################################################################
// spread_table_with_selection.cpp
// #############################################################################

//! spreads tables with a selection of isomorphism types


class spread_table_with_selection {
public:

	geometry::finite_geometries::spread_table_description *Spread_table_description;

	projective_geometry::projective_space_with_action *PA;

	geometry::finite_geometries::spread_domain *SD;

	int dimension_of_spread_elements;

	spread_classify *Spread_classify; // this used to be T
	algebra::field_theory::finite_field *F;
	int n;
	int q;
	int spread_size;
	int size_of_packing; // q^2 + q + 1
	int nb_lines;

	// the following two are now in Spread_table_description:
	//int f_select_spread;
	//std::string select_spread_text;

	int *select_spread;
	int select_spread_nb;


	std::string path_to_spread_tables;


	long int *spread_reps; // [nb_spread_reps * T->spread_size]
	int *spread_reps_idx; // [nb_spread_reps]
	long int *spread_orbit_length; // [nb_spread_reps]
	int nb_spread_reps;
	long int total_nb_of_spreads; // = sum i :  spread_orbit_length[i]
	int nb_iso_types_of_spreads;
	// the number of spreads
	// from the classification

	int *sorted_packing; // [size_of_packing]
	int *dual_packing; // [size_of_packing]

	geometry::finite_geometries::spread_table *Spread_table;
	int *tmp_isomorphism_type_of_spread; // for packing_swap_func

	miscellaneous::data_structures::bitvector *Bitvec;

	actions::action *A_on_spreads;

	spread_table_with_selection();
	~spread_table_with_selection();
	void do_spread_table_init(
			geometry::finite_geometries::spread_table_description *Spread_table_description,
			int verbose_level);
	void init_restricted_table(
		int verbose_level);
	void init(
		int verbose_level);
	void compute_spread_table(
			int verbose_level);
	void compute_spread_table_from_scratch(
			int verbose_level);
	void create_action_on_spreads(
			int verbose_level);
	int find_spread(
			long int *set, int verbose_level);
	long int *get_spread(
			int spread_idx);
	void find_spreads_containing_two_lines(
			std::vector<int> &v,
			int line1, int line2, int verbose_level);
	int test_if_packing_is_self_dual(
			int *packing, int verbose_level);
	void predict_spread_table_length(
			actions::action *A,
			groups::strong_generators *Strong_gens,
		int verbose_level);
	void make_spread_table(
			actions::action *A, actions::action *A2,
			groups::strong_generators *Strong_gens,
			long int **&Sets, int *&Prev,
			int *&Label, int *&first, int *&len,
			int *&isomorphism_type_of_spread,
			int verbose_level);
	void compute_covered_points(
		long int *&points_covered_by_starter,
		int &nb_points_covered_by_starter,
		long int *starter, int starter_size,
		int verbose_level);
	// points_covered_by_starter are the lines that
	// are contained in the spreads chosen for the starter
	void compute_free_points2(
		long int *&free_points2,
		int &nb_free_points2, long int *&free_point_idx,
		long int *points_covered_by_starter,
		int nb_points_covered_by_starter,
		long int *starter, int starter_size,
		int verbose_level);
	// free_points2 are actually the free lines,
	// i.e., the lines that are not
	// yet part of the partial packing
	void compute_live_blocks2(
			layer4_classification::solvers_package::exact_cover *EC,
			int starter_case,
		long int *&live_blocks2, int &nb_live_blocks2,
		long int *points_covered_by_starter,
		int nb_points_covered_by_starter,
		long int *starter, int starter_size,
		int verbose_level);
	void compute_adjacency_matrix(
			int verbose_level);
	int is_adjacent(
			int i, int j);

};








}}}



#endif /* SRC_LIB_TOP_LEVEL_SPREADS_SPREADS_H_ */
