// action_induce.cpp
//
// Anton Betten
// 1/1/2009

#include "../../layer2_discreta/discreta.h"
#include "../group_actions.h"

using namespace std;


namespace orbiter {
namespace layer3_group_actions {
namespace actions {


int action::least_moved_point_at_level(
		groups::sims *old_Sims,
		int level, int verbose_level)
{
	return old_Sims->least_moved_point_at_level(level, verbose_level);
}

void action::lex_least_base_in_place(
		groups::sims *old_Sims,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	long int *set;
	long int *old_base;
	int i, lmp, old_base_len;

	if (f_v) {
		cout << "action::lex_least_base_in_place action "
				<< label << " degree=" << degree << " base_len()=" << base_len() << endl;
		//int_vec_print(cout, Stabilizer_chain->base, base_len());
		//cout << endl;
		print_info();
		//cout << "the generators are:" << endl;
		//Sims->print_generators();
	}

	set = NEW_lint(degree);
	old_base = NEW_lint(base_len());
	old_base_len = base_len();
	for (i = 0; i < base_len(); i++) {
		old_base[i] = base_i(i);
	}



	for (i = 0; i < base_len(); i++) {
		if (f_v) {
			cout << "action::lex_least_base_in_place "
					"i=" << i << " / " << base_len() << endl;
		}
		set[i] = base_i(i);
		if (f_v) {
			cout << "action::lex_least_base_in_place "
					"i=" << i << " / " << base_len() << " set[i]=" << set[i] << endl;
		}
		if (f_v) {
			cout << "action::lex_least_base_in_place "
					"i=" << i << " computing the least moved point" << endl;
		}
		lmp = least_moved_point_at_level(
				old_Sims, i, verbose_level - 2);
		if (f_v) {
			cout << "action::lex_least_base_in_place "
					"i=" << i << " the least moved point is " << lmp << endl;
		}
		if (lmp >= 0 && lmp < base_i(i)) {
			if (f_v) {
				cout << "action::lex_least_base_in_place "
						"i=" << i << " least moved point = " << lmp
					<< " less than base point " << base_i(i) << endl;
				cout << "doing a base change:" << endl;
			}
			set[i] = lmp;
			base_change_in_place(i + 1, set, old_Sims, verbose_level);
			if (f_v) {
				cout << "action::lex_least_base_in_place "
						"after base_change_in_place: action:" << endl;
				print_info();
			}
 		}
	}
	if (f_v) {
		cout << "action::lex_least_base_in_place "
				"done, action " << label << " base=";
		//int_vec_print(cout, Stabilizer_chain->base, base_len());
		cout << endl;
		print_info();
		//cout << "the generators are:" << endl;
		//Sims->print_generators();
		int f_changed = false;

		if (old_base_len != base_len()) {
			f_changed = true;
		}
		if (!f_changed) {
			for (i = 0; i < base_len(); i++) {
				if (old_base[i] != base_i(i)) {
					f_changed = true;
					break;
				}
			}
		}
		if (f_changed) {
			cout << "The base has changed !!!" << endl;
			cout << "old base: ";
			Lint_vec_print(cout, old_base, old_base_len);
			cout << endl;
			cout << "new base: ";
			//int_vec_print(cout, Stabilizer_chain->base, base_len());
			cout << endl;
		}
	}
	FREE_lint(old_base);
	FREE_lint(set);
}

void action::lex_least_base(
		action *old_action, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	long int *set;
	action *old_A;
	int i, lmp;

	if (f_v) {
		cout << "action::lex_least_base action "
				<< old_action->label << " base=";
		//int_vec_print(cout, old_action->Stabilizer_chain->base, old_action->base_len());
		cout << endl;
	}
#if 0
	if (!f_has_sims) {
		cout << "action::lex_least_base fatal: does not have sims" << endl;
		exit(1);
	}
#endif


	if (f_v) {
		//cout << "the generators are:" << endl;
		//old_action->Sims->print_generators();
	}
	//A = NEW_OBJECT(action);

	set = NEW_lint(old_action->degree);

	old_A = old_action;

	if (!old_action->f_has_sims) {
		cout << "action::lex_least_base "
				"does not have Sims" << endl;
		exit(1);
	}

	for (i = 0; i < old_A->base_len(); i++) {

		set[i] = old_A->base_i(i);

		if (f_v) {
			cout << "action::lex_least_base "
					"calling least_moved_point_at_level " << i << endl;
		}

		lmp = old_A->least_moved_point_at_level(
				old_A->Sims, i, verbose_level - 2);

		if (lmp < old_A->base_i(i)) {
			if (f_v) {
				cout << "action::lex_least_base least moved point = " << lmp
					<< " less than base point " << old_A->base_i(i) << endl;
				cout << "doing a base change:" << endl;
			}
			set[i] = lmp;
			//A = NEW_OBJECT(action);

			action *A;

			A = old_A->Induced_action->base_change(
					i + 1,
					set,
					old_action->Sims,
					verbose_level - 2);
			old_A = A;
		}
	}
	old_A->Induced_action->base_change(
			old_A->base_len(),
			old_A->get_base(),
			old_action->Sims,
			verbose_level - 1);

	FREE_lint(set);
	if (f_v) {
		cout << "action::lex_least_base action " << label << " base=";
		//int_vec_print(cout, Stabilizer_chain->base, base_len());
		cout << endl;
	}
}

int action::test_if_lex_least_base(
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	action *AA;
	int i;

	if (f_v) {
		cout << "action::test_if_lex_least_base:" << endl;
		print_info();
	}

	AA = NEW_OBJECT(action);

	AA->lex_least_base(this, verbose_level);
	for (i = 0; i < base_len(); i++) {
		if (AA->base_len() >= i) {
			if (base_i(i) > AA->base_i(i)) {
				cout << "action::test_if_lex_least_base "
						"returns false" << endl;
				cout << "base[i]=" << base_i(i) << endl;
				cout << "AA->base[i]=" << AA->base_i(i) << endl;
				FREE_OBJECT(AA);
				return false;
			}
		}
	}
	FREE_OBJECT(AA);
	return true;
}

void action::base_change_in_place(
		int size, long int *set, groups::sims *old_Sims,
		int verbose_level)
{
	int f_v = (verbose_level >= 1);
	action *A;
	int i;

	if (f_v) {
		cout << "action::base_change_in_place" << endl;
	}
	//A = NEW_OBJECT(action);

	//action_global AG;


	if (f_v) {
		cout << "action::base_change_in_place "
				"before Induced_action->base_change" << endl;
	}
	A = Induced_action->base_change(size, set, old_Sims, verbose_level);
	if (f_v) {
		cout << "action::base_change_in_place "
				"after Induced_action->base_change" << endl;
	}
	Stabilizer_chain->free_base_data();
	if (f_v) {
		cout << "action::base_change_in_place "
				"after free_base_data" << endl;
	}
	Stabilizer_chain = NEW_OBJECT(stabilizer_chain_base_data);
	Stabilizer_chain->allocate_base_data(
			this, A->base_len(), verbose_level);
	//allocate_base_data(A->base_len);
	if (f_v) {
		cout << "action::base_change_in_place "
				"after allocate_base_data"
				<< endl;
	}
	set_base_len(A->base_len());
	for (i = 0; i < A->base_len(); i++) {
		base_i(i) = A->base_i(i);
	}
	if (f_v) {
		cout << "action::base_change_in_place after copying base" << endl;
	}


	A->Sims->A = this;
	A->Sims->gens.A = this;
	A->Sims->gens_inv.A = this;
		// not to forget: the sims also has an action pointer in it
		// and this one has to be changed to the old action
	if (f_v) {
		cout << "action::base_change_in_place "
				"after changing action pointer in A->Sims" << endl;
	}

	if (f_has_sims) {
		if (f_v) {
			cout << "action::base_change_in_place "
					"before FREE_OBJECT Sims" << endl;
			cout << "Sims=" << Sims << endl;
		}
		FREE_OBJECT(Sims);
		if (f_v) {
			cout << "action::base_change_in_place "
					"after FREE_OBJECT Sims" << endl;
		}
		Sims = NULL;
		f_has_sims = false;
	}

	if (f_v) {
		cout << "action::base_change_in_place after deleting sims" << endl;
	}

	if (f_v) {
		cout << "action::base_change_in_place before init_sims_only" << endl;
	}
	init_sims_only(
			A->Sims, verbose_level);
	if (f_v) {
		cout << "action::base_change_in_place after init_sims_only" << endl;
	}

	if (f_has_strong_generators) {
		f_has_strong_generators = false;
		FREE_OBJECT(Strong_gens);
		Strong_gens = NULL;
	}

	A->f_has_sims = false;
	A->Sims = NULL;

	if (f_v) {
		cout << "action::base_change_in_place "
				"before FREE_OBJECT(A)" << endl;
	}
	FREE_OBJECT(A);
	if (f_v) {
		cout << "action::base_change_in_place "
				"after FREE_OBJECT(A)" << endl;
	}

	compute_strong_generators_from_sims(verbose_level - 3);

	if (f_v) {
		cout << "action::base_change_in_place finished, created action"
				<< endl;
		print_info();
		//cout << "generators are:" << endl;
		//Sims->print_generators();
		//cout << "Sims:" << endl;
		//Sims->print(3);
	}
	if (f_v) {
		cout << "action::base_change_in_place done" << endl;
	}
}




int action::choose_next_base_point_default_method(
		int *Elt, int verbose_level)
{
	int f_v = (verbose_level >= 1);
	int b;

	if (f_v) {
		cout << "action::choose_next_base_point_default_method" << endl;
		cout << "action::choose_next_base_point_default_method action = " << label << endl;
		cout << "action::choose_next_base_point_default_method "
				"calling Group_element->find_non_fixed_point" << endl;
	}
	b = Group_element->find_non_fixed_point(
			Elt, verbose_level - 1);
	if (b == -1) {
		if (f_v) {
			cout << "action::choose_next_base_point_default_method "
					"cannot find another base point" << endl;
		}
		return -1;
	}
	if (f_v) {
		cout << "action::choose_next_base_point_default_method "
				"current base: ";
		//int_vec_print(cout, Stabilizer_chain->base, base_len());
		cout << " choosing next base point to be " << b << endl;
	}
	return b;
}

void action::generators_to_strong_generators(
	int f_target_go,
	algebra::ring_theory::longinteger_object &target_go,
	data_structures_groups::vector_ge *gens,
	groups::strong_generators *&Strong_gens,
	int verbose_level)
// calls create_sims_from_generators_randomized
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "action::generators_to_strong_generators" << endl;
		if (f_target_go) {
			cout << "induced_action::generators_to_strong_generators "
					"trying to create a group of order " << target_go << endl;
		}
	}

	groups::sims *S;

	if (f_v) {
		cout << "action::generators_to_strong_generators "
				"before create_sims_from_generators_randomized" << endl;
	}

	S = create_sims_from_generators_randomized(
		gens, f_target_go,
		target_go,
		verbose_level - 2);

	if (f_v) {
		cout << "action::generators_to_strong_generators "
				"after create_sims_from_generators_randomized" << endl;
	}

	Strong_gens = NEW_OBJECT(groups::strong_generators);
	if (f_v) {
		cout << "action::generators_to_strong_generators "
				"before Strong_gens->init_from_sims" << endl;
	}
	Strong_gens->init_from_sims(
			S, verbose_level - 5);

	FREE_OBJECT(S);

	if (f_v) {
		cout << "action::generators_to_strong_generators done" << endl;
	}
}



void action::find_small_generating_set(
	data_structures_groups::vector_ge *gens,
	algebra::ring_theory::longinteger_object &target_go,
	data_structures_groups::vector_ge *&generating_set_small,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "action::find_small_generating_set" << endl;
	}
	if (f_v) {
		cout << "action::find_small_generating_set success, "
				"The original generating set has size " << gens->len << endl;
	}

	algebra::ring_theory::longinteger_domain D;

	combinatorics::other_combinatorics::combinatorics_domain Combi;

	int sz;
	long int N, idx;
	int *subset;
	int f_success = false;

	subset = NEW_int(gens->len);

	for (sz = 2; sz < gens->len; sz++) {

		if (f_v) {
			cout << "action::find_small_generating_set success "
					"trying subset of size " << sz << endl;
		}


		N = Combi.binomial_lint(
				gens->len, sz);

		if (f_v) {
			cout << "action::find_small_generating_set success "
					"the number of subsets of size " << sz << " is equal to " << N << endl;
		}

		for (idx = 0; idx < N; idx++) {

			data_structures_groups::vector_ge *gens_subset;

			Combi.unrank_k_subset(
					idx, subset, gens->len, sz);


			if (f_v) {
				cout << "action::find_small_generating_set success "
						"trying subset " << idx << " / " << N << " : ";
				Int_vec_print(cout, subset, sz);
				cout << endl;
			}


			gens->extract_subset(
					gens_subset, subset, sz, 0 /* verbose_level */);

			groups::sims *S;
			algebra::ring_theory::longinteger_object go;

			generate_group_without_target_go(gens_subset, S, verbose_level - 2);


			S->group_order(go);

			if (D.compare(
					go, target_go) == 0) {

				if (f_v) {
					cout << "action::find_small_generating_set success "
							"success: subset " << idx << " / " << N << " is a small generating set" << endl;
					cout << "action::find_small_generating_set success "
							"go = " << go << endl;
					cout << "action::find_small_generating_set success "
							"target_go = " << target_go << endl;
				}

				f_success = true;
				generating_set_small = gens_subset;
				FREE_OBJECT(S);
				break;
			}

			FREE_OBJECT(gens_subset);
			FREE_OBJECT(S);


		}

		if (f_success) {
			break;
		}



	}

	FREE_int(subset);

	if (f_success) {
		if (f_v) {
			cout << "action::find_small_generating_set success "
					"found a small generating set of size " << generating_set_small->len << endl;
			cout << "action::find_small_generating_set success "
					"The original generating set has size " << gens->len << endl;
		}

	}
	else {
		if (f_v) {
			cout << "action::find_small_generating_set "
					"failure to find a small generating set, "
					"copying the original generating set" << endl;
		}

		gens->copy(
				generating_set_small, verbose_level - 2);

	}


	if (f_v) {
		cout << "action::find_small_generating_set done" << endl;
	}
}


void action::generate_group_without_target_go(
	data_structures_groups::vector_ge *gens,
	groups::sims *&S,
	int verbose_level)
{
	int f_v = (verbose_level >= 1);

	if (f_v) {
		cout << "action::generate_group_without_target_go" << endl;
	}

	//groups::sims *S;

	algebra::ring_theory::longinteger_object target_go_dummy;
	//algebra::ring_theory::longinteger_object go;

	if (f_v) {
		cout << "action::generate_group_without_target_go "
				"before create_sims_from_generators_randomized" << endl;
	}

	S = create_sims_from_generators_randomized(
		gens, false /* f_target_go */,
		target_go_dummy,
		verbose_level - 2);

	if (f_v) {
		cout << "action::generate_group_without_target_go "
				"after create_sims_from_generators_randomized" << endl;
	}

#if 0
	S->group_order(go);

	Strong_gens = NEW_OBJECT(groups::strong_generators);
	if (f_v) {
		cout << "action::generate_group_without_target_go "
				"before Strong_gens->init_from_sims" << endl;
	}
	Strong_gens->init_from_sims(
			S, verbose_level - 5);

	FREE_OBJECT(S);
#endif

	if (f_v) {
		cout << "action::generate_group_without_target_go done" << endl;
	}
}



}}}

