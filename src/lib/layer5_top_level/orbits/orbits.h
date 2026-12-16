/*
 * orbits.h
 *
 *  Created on: Feb 16, 2024
 *      Author: betten
 */

#ifndef SRC_LIB_LAYER5_TOP_LEVEL_ORBITS_ORBITS_H_
#define SRC_LIB_LAYER5_TOP_LEVEL_ORBITS_ORBITS_H_


namespace orbiter {
namespace layer5_applications {
namespace orbits {



// #############################################################################
// classify_cubic_surfaces_description.cpp
// #############################################################################

//! to describe a problem of classification of cubic surfaces



class classify_cubic_surfaces_description {

public:

	// doc/tables/commands/classify_cubic_surfaces.csv

	int f_use_double_sixes;

	int f_projective_space;
	std::string projective_space_label;

	int f_poset_classification_control;
	std::string poset_classification_control_object;


	classify_cubic_surfaces_description();
	~classify_cubic_surfaces_description();
	int read_arguments(
			int argc, std::string *argv,
		int verbose_level);
	void print();


};



// #############################################################################
// orbit_cascade.cpp
// #############################################################################

//! a cascade of nested orbit algorithms


class orbit_cascade {
public:

	int N; // total size of the set
	int k; // size of the subsets

	// we assume that N = 3 * k

	groups::any_group *G;

	layer4_classification::poset_classification::poset_classification_control *Control;
	layer3_group_actions::combinatorics_with_groups::poset_with_group_action *Primary_poset;
	layer4_classification::poset_classification::poset_classification *Orbits_on_primary_poset;

	int number_primary_orbits;
	groups::strong_generators **stabilizer_gens;
		// [number_primary_orbits]
	long int *Reps_and_complements;
		// [number_primary_orbits * degree]

	actions::action **A_restricted;
	layer3_group_actions::combinatorics_with_groups::poset_with_group_action **Secondary_poset;
		// [number_primary_orbits]
	layer4_classification::poset_classification::poset_classification **orbits_secondary_poset;
		// [number_primary_orbits]

	int *nb_orbits_secondary;
		// [number_primary_orbits]
	int *flag_orbit_first;
		// [number_primary_orbits]
	int nb_orbits_secondary_total;

	layer4_classification::invariant_relations::flag_orbits *Flag_orbits;

	int nb_orbits_reduced;

	layer4_classification::invariant_relations::classification_step *Partition_orbits;
		// [nb_orbits_reduced]


	orbit_cascade();
	~orbit_cascade();
	void init(
			int N, int k, groups::any_group *G,
			std::string &Control_label,
			int verbose_level);
	void downstep(
			int verbose_level);
	void upstep(
			std::vector<long int> &Ago, int verbose_level);

};








// #############################################################################
// orbits_create_description.cpp
// #############################################################################

//! to describe an orbit problem



class orbits_create_description {

public:

	// tables/commands/orbits_create1.csv


	int f_on_points;

	int f_on_points_with_generators;
	std::string on_points_with_generators_gens_label;

	int f_on_subsets;
	int on_subsets_size;
	std::string on_subsets_poset_classification_control_label;

	int f_of_one_subset;
	std::string of_one_subset_label;

	int f_on_subspaces;
	int on_subspaces_dimension;
	std::string on_subspaces_poset_classification_control_label;

	int f_on_tensors;
	int on_tensors_dimension;
	std::string on_tensors_poset_classification_control_label;

	int f_on_partition;
	int on_partition_k;
	std::string on_partition_poset_classification_control_label;

	int f_on_polynomials;
	std::string on_polynomials_ring;

	int f_on_polynomials_memory_efficient;
	std::string on_polynomials_memory_efficient_ring;

	int f_on_polynomials_with_bitvector_first;
	std::string on_polynomials_with_bitvector_first_ring;

	int f_on_polynomials_with_bitvector_continue;
	std::string on_polynomials_with_bitvector_continue_ring;
	int on_polynomials_with_bitvector_continue_previous_orbit;

	int f_of_one_polynomial;
	std::string of_one_polynomial_ring;
	std::string of_one_polynomial_equation;

	int f_on_cubic_curves;
	std::string on_cubic_curves_control;

	int f_on_cubic_surfaces;
	//std::string on_cubic_surfaces_PA;
	std::string on_cubic_surfaces_classify;

	int f_on_arcs;
	std::string on_arcs_control;



	// ToDo: undocumented:
	int f_classify_semifields;
	std::string classify_semifields_PA;
	std::string classify_semifields_control;
	semifields::semifield_classify_description
		*Classify_semifields_description;

	// ToDo: undocumented:
	int f_on_boolean_functions;
	std::string on_boolean_functions_PA;


	int f_classification_by_canonical_form;
	canonical_form::canonical_form_classifier_description
		*Canonical_form_classifier_description;


	// tables/commands/orbits_create2.csv

	int f_conjugacy_classes_by_magma;



	int f_group;
	std::string group_label;

	int f_group_action;
	std::string group_action_label;

	int f_generators;
	std::string generators_label;


#if 0
	int f_override_generators;
	std::string override_generators_label;
#endif

	int f_print_interval;
	int print_interval;

	orbits_create_description();
	~orbits_create_description();
	int read_arguments(
			int argc, std::string *argv,
		int verbose_level);
	void print();

};


// #############################################################################
// orbits_create.cpp
// #############################################################################

//! to create orbits



class orbits_create {

public:
	orbits_create_description *Descr;

	groups::any_group *Group;
	groups::any_group *Group_action;

	int f_has_generators;
	int f_generators_is_group;
	groups::any_group *Generators;
	int f_generators_is_vector_ge;
	data_structures_groups::vector_ge *Generators_vector_ge;



	std::string prefix;
	std::string label_txt;
	std::string label_tex;


	int f_has_Orb;
	groups::orbits_on_something *Orb;

	int f_has_On_subsets;
	layer4_classification::poset_classification::poset_classification *On_subsets;

	int f_has_On_Subspaces;
	orbits_on_subspaces *On_Subspaces;

	int f_has_On_tensors;
	apps_geometry::tensor_classify *On_tensors;

	int f_has_Cascade;
	orbit_cascade *Cascade;

	int f_has_On_polynomials;
	orbits_on_polynomials *On_polynomials;

	int f_has_Of_One_polynomial;
	orbits_on_polynomials *Of_One_polynomial;

	int f_has_on_cubic_curves;
	apps_geometry::arc_generator_description
				*Arc_generator_description;
	geometry::algebraic_geometry::cubic_curve *CC;
	apps_geometry::cubic_curve_with_action *CCA;
	apps_geometry::classify_cubic_curves *CCC;


	int f_has_cubic_surfaces;
	applications_in_algebraic_geometry::cubic_surfaces_and_double_sixes::surface_classify_wedge *SCW;

	int f_has_arcs;
	apps_geometry::arc_generator_description
				*Arc_generator_description_for_arcs;
	apps_geometry::arc_generator *Arc_generator;


	int f_has_semifields;
	semifields::semifield_classify_with_substructure *Semifields;

	int f_has_boolean_functions;
	combinatorics::special_functions::boolean_function_domain *BF;
	apps_combinatorics::boolean_function_classify *BFC;

	int f_has_classification_by_canonical_form;
	canonical_form::canonical_form_classifier *Canonical_form_classifier;

	int f_has_conjugacy_classes_by_magma;
	layer5_applications::apps_algebra::classes_of_elements_expanded *Classes_of_elements_expanded;
	data_structures_groups::vector_ge *Classes_of_elements_expanded_Reps;


	orbits_create();
	~orbits_create();
	void init(
			orbits_create_description *Descr,
			int verbose_level);
	void get_generators(
			int verbose_level);
	void do_on_points(
			int verbose_level);
	void do_orbits_on_points_with_generators(
			int verbose_level);
	void do_on_subsets(
			int verbose_level);
	void do_orbit_of_one_subset(
			int verbose_level);
	void do_orbits_on_subspaces(
			int verbose_level);
	void do_orbits_on_tensors(
			int verbose_level);
	void do_orbits_on_partition(
			int verbose_level);
	void do_orbits_on_polynomials(
			int verbose_level);
	void do_on_polynomials_with_bitvector_first(
			int verbose_level);
	void do_on_polynomials_with_bitvector_continue(
			int verbose_level);
	void do_orbit_of_one_polynomial(
			int verbose_level);
	void do_classify_cubic_curves(
			int verbose_level);
	void do_classify_cubic_surfaces(
			int verbose_level);
	void do_classify_arcs(
			int verbose_level);
	void do_classify_semifields(
			int verbose_level);
	void do_on_boolean_functions(
			int verbose_level);
	void do_classification_by_canonical_form(
			int verbose_level);
	void do_conjugacy_classes_by_magma(
			int verbose_level);

};


// #############################################################################
// orbits_global.cpp
// #############################################################################

//! global functions for orbits


class orbits_global {
public:


	orbits_global();
	~orbits_global();
	void compute_orbit_of_set(
			long int *the_set, int set_size,
			actions::action *A1, actions::action *A2,
			data_structures_groups::vector_ge *gens,
			std::string &label_set,
			std::string &label_group,
			long int *&Table,
			int &orbit_length,
			int verbose_level);
	// called by any_group::orbits_on_set_from_file
	void orbits_on_points(
			actions::action *A_base,
			actions::action *A2,
			groups::strong_generators *Strong_gens,
			int f_load_save,
			std::string &prefix,
			int print_interval,
			groups::orbits_on_something *&Orb,
			int verbose_level);
	void orbits_on_points_from_vector_ge(
			actions::action *A_base,
			actions::action *A2,
			data_structures_groups::vector_ge *gens,
			int f_load_save,
			std::string &prefix,
			int print_interval,
			groups::orbits_on_something *&Orb,
			int verbose_level);
#if 0
	void orbits_on_set_system_from_file(
			groups::any_group *AG,
			std::string &fname_csv,
			int number_of_columns, int first_column,
			int verbose_level);
	void orbits_on_set_from_file(
			groups::any_group *AG,
			std::string &fname_csv, int verbose_level);
#endif
	void orbit_of(
			groups::any_group *AG,
			int point_idx, int verbose_level);
	void orbits_on_points(
			groups::any_group *AG,
			groups::orbits_on_something *&Orb,
			int print_interval,
			int verbose_level);
	void orbits_on_points_from_generators(
			groups::any_group *AG,
			data_structures_groups::vector_ge *gens,
			int print_interval,
			groups::orbits_on_something *&Orb,
			int verbose_level);

	void orbits_on_subsets(
			actions::action *A_base,
			actions::action *A_action,
			groups::strong_generators *Subgroup_gens,
			layer4_classification::poset_classification::poset_classification_control *Control,
			layer4_classification::poset_classification::poset_classification *&PC,
			int subset_size,
			int verbose_level);
	void orbits_of_one_subset(
			groups::any_group *AG,
			long int *set, int sz,
			std::string &label_set,
			actions::action *A_base, actions::action *A,
			long int *&Table,
			int &size,
			int verbose_level);
	void orbits_on_poset_post_processing(
			actions::action *A_base,
			actions::action *A_action,
			layer4_classification::poset_classification::poset_classification *PC,
			int depth,
			int verbose_level);
#if 0
	void do_orbits_on_group_elements_under_conjugation(
			apps_algebra::any_group *AG,
			std::string &fname_group_elements_coded,
			std::string &fname_transporter,
			int verbose_level);
#endif
	void linear_codes_with_bounded_minimum_distance(
			layer4_classification::poset_classification::poset_classification_control *Control,
			group_constructions::linear_group *LG,
			int d, int target_depth,
			layer4_classification::poset_classification::poset_classification *&PC,
			int verbose_level);
	void do_orbits_on_subspaces(
			groups::any_group *Any_group,
			layer4_classification::poset_classification::poset_classification_control *Control,
			orbits::orbits_on_subspaces *&OoS,
			int depth, int verbose_level);
	void do_tensor_classify(
			groups::any_group *Any_group,
			std::string &control_label,
			apps_geometry::tensor_classify *&T,
			int depth, int verbose_level);
	void do_tensor_permutations(
			groups::any_group *Any_group,
			int verbose_level);
	void do_linear_codes(
			groups::any_group *Any_group,
			std::string &control_label,
			int minimum_distance,
			int target_size,
			layer4_classification::poset_classification::poset_classification *&PC,
			int verbose_level);
	void do_classify_ovoids(
			groups::any_group *Any_group,
			apps_geometry::ovoid_classify_description
				*Ovoid_classify_description,
			int verbose_level);
	void conjugacy_class_of(
			groups::any_group *Any_group,
			std::string &label_of_class,
			std::string &elt_data,
			int verbose_level);
	// uses orbits_schreier::orbit_of_sets
	// needs Subgroup_sims to set up action by conjugation
	// uses Any_group->Subgroup_sims as base group

};



// #############################################################################
// orbits_on_pairs.cpp
// #############################################################################

//! orbits on pairs with an explicit table


class orbits_on_pairs {
public:

	groups::strong_generators *Strong_gens;
	actions::action *A;
	actions::action *A0;

	int V; // A0->degree

	layer4_classification::poset_classification::poset_classification_control *Control;
	layer3_group_actions::combinatorics_with_groups::poset_with_group_action *Poset;
	layer4_classification::poset_classification::poset_classification *Poset_classification;

	// orbits on pairs:
	int *pair_orbit; // [V * V]
	int nb_orbits;
	int *transporter;
	int *tmp_Elt;
	int *orbit_length; // [nb_orbits]

	orbits_on_pairs();
	~orbits_on_pairs();
	void init(
			std::string &control_label,
			groups::strong_generators *Strong_gens,
			actions::action *A,
			actions::action *A0,
			int verbose_level);
	void compute_orbits_on_pairs(
			int verbose_level);
	void compute_pair_orbit_table(
			int verbose_level);
	int find_pair_orbit_by_tracing(
			int i, int j, int verbose_level);
	int find_pair_orbit(
			int i, int j, int verbose_level);

};



// #############################################################################
// orbits_on_polynomials.cpp
// #############################################################################


//! orbits on polynomials using either groups::schreier or layer4_classification::orbits_schreier::orbit_of_equations

class orbits_on_polynomials {
public:

	group_constructions::linear_group *LG;
	int degree_of_poly;

	algebra::field_theory::finite_field *F;
	actions::action *A;
	int n;
	algebra::ring_theory::longinteger_object go;

	algebra::ring_theory::homogeneous_polynomial_domain *HPD;


	actions::action *A2; // induced_action_on_homogeneous_polynomials

	int *Elt1;
	int *Elt2;
	int *Elt3;


	int f_has_small_generating_set;
	data_structures_groups::vector_ge *generating_set_small;
	algebra::ring_theory::longinteger_object target_go;
	int target_go_log2;

	// initialized by init:
	int f_has_Sch;
	groups::schreier *Sch;
	algebra::ring_theory::longinteger_object full_go;

	// initialized by orbit_of_one_polynomial:
	int f_has_Orb;
	layer4_classification::orbits_schreier::orbit_of_equations *Orb;

	std::string fname_base;
	std::string fname_csv;
	std::string fname_report;

	data_structures_groups::orbit_transversal *T;
	int *Nb_pts; // [T->nb_orbits]
	std::vector<std::vector<long int> > Points;


	orbits_on_polynomials();
	~orbits_on_polynomials();
	void init_Schreier(
			group_constructions::linear_group *LG,
			algebra::ring_theory::homogeneous_polynomial_domain *HPD,
			int print_interval,
			int verbose_level);
	void init_Schreier_with_generators(
			group_constructions::linear_group *LG,
			algebra::ring_theory::homogeneous_polynomial_domain *HPD,
			data_structures_groups::vector_ge *generating_set,
			int print_interval,
			int verbose_level);
	void init_memory_efficient(
			group_constructions::linear_group *LG,
			algebra::ring_theory::homogeneous_polynomial_domain *HPD,
			data_structures_groups::vector_ge *generating_set,
			int print_interval,
			int verbose_level);
	void init_bitvector_first(
			group_constructions::linear_group *LG,
			algebra::ring_theory::homogeneous_polynomial_domain *HPD,
			data_structures_groups::vector_ge *generating_set,
			int print_interval,
			int verbose_level);
	int init_bitvector_continue(
			group_constructions::linear_group *LG,
			algebra::ring_theory::homogeneous_polynomial_domain *HPD,
			data_structures_groups::vector_ge *generating_set,
			int print_interval,
			int idx_of_last_orbit,
			int verbose_level);
	int complete_orbits(
			int &idx_of_last_orbit,
			int verbose_level);
	void orbit_of_one_polynomial(
			group_constructions::linear_group *LG,
			algebra::ring_theory::homogeneous_polynomial_domain *HPD,
			algebra::expression_parser::symbolic_object_builder *Symbol,
			int verbose_level);
	void compute_points(
			int verbose_level);
	void report(
			int verbose_level);
	void report_detailed_list(
			std::ostream &ost,
			int verbose_level);
	void prepare_data(
			std::string &headings,
			std::string *&Table,
			int &nb_rows, int &nb_cols,
			int verbose_level);
	void prepare_data_detailed(
			geometry::projective_geometry::projective_space *P,
			std::string &headings,
			std::string *&Table,
			int &nb_rows, int &nb_cols,
			int verbose_level);
	void create_heading(
			std::string &heading, int &nb_cols);
	void create_heading_detailed(
			std::string &heading, int &nb_cols);
	void create_vector_of_strings(
			int orbit_idx,
			std::vector<std::string> &v,
			int verbose_level);
	void create_vector_of_strings_detailed(
			int orbit_idx,
			geometry::projective_geometry::projective_space *P,
			std::vector<std::string> &v,
			int verbose_level);

	void export_something(
			std::string &what, std::string &extra,
			std::string &fname, int verbose_level);
	void export_something_worker(
			std::string &fname_base,
			std::string &what,
			std::string &extra,
			std::string &fname,
			int verbose_level);
#if 0
	void compute_small_generating_set(
			int verbose_level);
#endif

};



// #############################################################################
// orbits_on_subspaces.cpp
// #############################################################################


//! orbits of a group on subspaces of a vector space

class orbits_on_subspaces {
public:
	//group_theoretic_activity *GTA;
	groups::any_group *Group;

	// local data for orbits on subspaces:
	layer3_group_actions::combinatorics_with_groups::poset_with_group_action
		*orbits_on_subspaces_Poset;
	layer4_classification::poset_classification::poset_classification
		*orbits_on_subspaces_PC;
	algebra::linear_algebra::vector_space *orbits_on_subspaces_VS;
	int *orbits_on_subspaces_M;
	int *orbits_on_subspaces_base_cols;


	orbits_on_subspaces();
	~orbits_on_subspaces();
	void init(
			groups::any_group *Group,
			layer4_classification::poset_classification::poset_classification_control *Control,
			int depth,
			int verbose_level);


};





// #############################################################################
// poset_classification_activity_description.cpp
// #############################################################################


//! description on an activity for the poset classification after it has been computed


class poset_classification_activity_description {

public:

	// TABLES/poset_classification_activity_1.tex

	int f_report;
	layer4_classification::poset_classification::poset_classification_report_options *report_options;

	int f_export_level_to_cpp;
	int export_level_to_cpp_level;
	int f_export_history_to_cpp;
	int export_history_to_cpp_level;


	int f_write_tree; // create a tree
	std::string write_tree_draw_options;

	int f_find_node_by_stabilizer_order;
	int find_node_by_stabilizer_order;


	int f_draw_poset;
	std::string draw_poset_draw_options;

	int f_draw_full_poset;
	std::string draw_full_poset_draw_options;

	int f_plesken_ring;


	int f_print_data_structure;

	int f_list;
	int f_list_all;
	int f_table_of_nodes;
	int f_make_relations_with_flag_orbits;

	int f_level_summary_csv;
	int f_orbit_reps_csv;


	int f_node_label_is_group_order;
	int f_node_label_is_element;

	int f_show_orbit_decomposition;
	int f_show_stab;
	int f_save_stab;
	int f_show_whole_orbits;



	int f_export_schreier_trees;
	int f_draw_schreier_trees;
	std::string schreier_tree_prefix;
			// comes after problem_label_with_path




	// TABLES/poset_classification_activity_2.tex


	int f_test_multi_edge_in_decomposition_matrix;



	std::vector<std::string> recognize;

	int f_pair_relations_within_orbit;
	int pair_relations_within_orbit_idx;

	int f_export_orbits_long;

	int f_export_single_orbit_long;
	int export_single_orbit_long_level;
	int export_single_orbit_long_index;

	poset_classification_activity_description();
	~poset_classification_activity_description();
	int read_arguments(
		int argc, std::string *argv,
		int verbose_level);
	void print();

};


// #############################################################################
// poset_classification_activity.cpp
// #############################################################################


//! an activity for the poset classification after it has been computed


class poset_classification_activity {

public:

	poset_classification_activity_description *Descr;
	layer4_classification::poset_classification::poset_classification *PC;
	int actual_size;


	poset_classification_activity();
	~poset_classification_activity();
	void init(
			poset_classification_activity_description *Descr,
			layer4_classification::poset_classification::poset_classification *PC,
			int actual_size,
			int verbose_level);
	void perform_work(
			int &nb_output,
			miscellaneous::orbiter_kernel_system::orbiter_symbol_table_entry *&Output,
			int verbose_level);





};






}}}



#endif /* SRC_LIB_LAYER5_TOP_LEVEL_ORBITS_ORBITS_H_ */
